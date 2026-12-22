from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class StanceKeypoints:
    neck: np.ndarray            # (x, y, confidence)
    left_shoulder: np.ndarray   # (x, y, confidence)
    right_shoulder: np.ndarray  # (x, y, confidence)
    left_ankle: np.ndarray      # (x, y, confidence)
    right_ankle: np.ndarray     # (x, y, confidence)


def build_stance_keypoints(
    landmarks_xyc: dict, frame_w: int, frame_h: int
) -> StanceKeypoints:
    """Convert normalized [0..1] landmarks into pixel coordinates and derive neck point."""
    def to_px(pt):
        return np.array(
            [pt[0] * frame_w, pt[1] * frame_h, pt[2]],
            dtype=np.float32,
        )

    l_sh = to_px(landmarks_xyc["left_shoulder"])
    r_sh = to_px(landmarks_xyc["right_shoulder"])
    l_ak = to_px(landmarks_xyc["left_ankle"])
    r_ak = to_px(landmarks_xyc["right_ankle"])

    if "neck" in landmarks_xyc:
        neck = to_px(landmarks_xyc["neck"])
    else:
        neck = np.array(
            [
                0.5 * (l_sh[0] + r_sh[0]),
                0.5 * (l_sh[1] + r_sh[1]),
                min(l_sh[2], r_sh[2]),
            ],
            dtype=np.float32,
        )

    return StanceKeypoints(
        neck=neck,
        left_shoulder=l_sh,
        right_shoulder=r_sh,
        left_ankle=l_ak,
        right_ankle=r_ak,
    )


class PoseExtractor:
    """MediaPipe Pose wrapper supporting both solutions and Tasks PoseLandmarker."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        model_path: str = "models/pose_landmark_lite.task",
    ):
        import mediapipe as mp

        self._mp = mp
        self._pose = None
        self._landmarker = None
        self._fallback_mode = False
        self._init_error = None

        try:
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
                self._mode = "solutions"
                self._pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=0.5,
                )
            else:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision

                model_file = Path(model_path)
                if not model_file.exists():
                    raise FileNotFoundError(
                        f"Pose model not found at '{model_file}'. Download pose_landmark_lite.task."
                    )

                self._mode = "tasks"
                options = vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(model_file)),
                    running_mode=vision.RunningMode.IMAGE,
                    min_pose_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=0.5,
                )
                self._landmarker = vision.PoseLandmarker.create_from_options(options)
        except (OSError, RuntimeError) as exc:
            self._mode = "fallback"
            self._fallback_mode = True
            self._init_error = str(exc)

    def extract(self, frame_bgr: np.ndarray) -> StanceKeypoints | None:
        if self._fallback_mode:
            return None

        import cv2

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self._mode == "solutions":
            if self._pose is None:
                return None
            res = self._pose.process(rgb)
            if not res.pose_landmarks:
                return None
            lm = res.pose_landmarks.landmark
            idx = self._mp.solutions.pose.PoseLandmark

            def get_pt(enum_val):
                p = lm[enum_val.value]
                return (p.x, p.y, getattr(p, "visibility", 1.0))

            landmarks_xyc = {
                "left_shoulder": get_pt(idx.LEFT_SHOULDER),
                "right_shoulder": get_pt(idx.RIGHT_SHOULDER),
                "left_ankle": get_pt(idx.LEFT_ANKLE),
                "right_ankle": get_pt(idx.RIGHT_ANKLE),
            }
            return build_stance_keypoints(landmarks_xyc, w, h)

        if self._landmarker is None:
            return None

        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_image)
        if not res.pose_landmarks:
            return None

        lm = res.pose_landmarks[0]

        def get_idx(i):
            p = lm[i]
            vis = getattr(p, "visibility", None)
            conf = float(vis) if vis is not None else float(getattr(p, "presence", 1.0))
            return (p.x, p.y, conf)

        landmarks_xyc = {
            "left_shoulder": get_idx(11),
            "right_shoulder": get_idx(12),
            "left_ankle": get_idx(27),
            "right_ankle": get_idx(28),
        }
        return build_stance_keypoints(landmarks_xyc, w, h)

    def close(self):
        if self._mode == "solutions":
            if self._pose is not None:
                self._pose.close()
        elif self._mode == "tasks":
            if self._landmarker is not None:
                self._landmarker.close()