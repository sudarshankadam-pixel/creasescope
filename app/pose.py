import logging
import os
import urllib.request
import cv2
import numpy as np

logger = logging.getLogger("creasescope")

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)


def _empty_landmarks(num_frames: int, fps: float, width: int, height: int):
    if num_frames <= 0:
        arr = np.empty((0, 33, 3), dtype=np.float32)
    else:
        arr = np.full((num_frames, 33, 3), np.nan, dtype=np.float32)
        arr[:, :, 2] = 0.0
    return arr, fps, (width, height)


def _read_video_meta_and_frames(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video open nahi ho paayi: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)

    cap.release()
    return frames, float(fps), W, H


def extract_pose(video_path: str, model_path: str = "pose_landmarker_heavy.task"):
    frames, fps, W, H = _read_video_meta_and_frames(video_path)

    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        if not os.path.exists(model_path):
            urllib.request.urlretrieve(MODEL_URL, model_path)

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        all_lm = []
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            for frame_idx, frame in enumerate(frames):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int((frame_idx / fps) * 1000)

                res = landmarker.detect_for_video(mp_image, timestamp_ms)

                if res.pose_landmarks and len(res.pose_landmarks) > 0:
                    pts = res.pose_landmarks[0]
                    lm = [
                        [
                            p.x * W,
                            p.y * H,
                            getattr(p, "visibility", 1.0)
                            if getattr(p, "visibility", None) is not None
                            else 1.0,
                        ]
                        for p in pts
                    ]
                else:
                    lm = [[np.nan, np.nan, 0.0]] * 33

                all_lm.append(lm)

        if len(all_lm) == 0:
            return _empty_landmarks(0, fps, W, H)

        return np.array(all_lm, dtype=np.float32), fps, (W, H)

    except (OSError, ImportError, RuntimeError) as exc:
        logger.warning(
            "MediaPipe PoseLandmarker unavailable (%s). Returning fallback landmarks.",
            exc,
        )
        return _empty_landmarks(len(frames), fps, W, H)