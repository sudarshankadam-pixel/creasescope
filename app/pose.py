import os
import urllib.request
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)


def extract_pose(video_path: str, model_path: str = "pose_landmarker_heavy.task"):
    if not os.path.exists(model_path):
        urllib.request.urlretrieve(MODEL_URL, model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video open nahi ho paayi: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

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
    frame_idx = 0

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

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
            frame_idx += 1

    cap.release()
    return np.array(all_lm, dtype=np.float32), fps, (W, H)