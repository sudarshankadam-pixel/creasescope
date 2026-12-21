from pathlib import Path
import cv2


def extract_frames(
    video_path: str,
    sample_every_n: int = 2,
    target_width: int = 960,
    max_frames: int | None = None,
):
    """Yield (frame_idx, timestamp_sec, frame_bgr) from a batting video."""
    cap = cv2.VideoCapture(str(Path(video_path)))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_idx = 0
    yielded = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % max(1, sample_every_n) == 0:
                h, w = frame.shape[:2]
                if target_width and w > target_width:
                    scale = target_width / float(w)
                    frame = cv2.resize(
                        frame,
                        (target_width, max(1, int(round(h * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )

                timestamp_sec = frame_idx / fps
                yield frame_idx, timestamp_sec, frame
                yielded += 1

                if max_frames is not None and yielded >= max_frames:
                    break

            frame_idx += 1
    finally:
        cap.release()