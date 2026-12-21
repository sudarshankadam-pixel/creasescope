import logging
from pathlib import Path

logger = logging.getLogger("creasescope")


def load_pose_landmarker(model_path: str = "pose_landmarker_heavy.task"):
    """
    Tries to load MediaPipe PoseLandmarker cleanly.
    If Linux GLES/GL shared libraries (like libGLESv2.so.2) are missing,
    returns None and sets fallback_mode=True instead of crashing the pipeline.
    """
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        task_file = Path(model_path)
        if not task_file.exists():
            logger.warning("Pose model file not found at %s; using fallback mode.", model_path)
            return None, True, f"Model file missing ({model_path}); running fallback telemetry."

        base_options = python.BaseOptions(model_asset_path=str(task_file))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        landmarker = vision.PoseLandmarker.create_from_options(options)
        return landmarker, False, None

    except (OSError, ImportError, RuntimeError) as exc:
        logger.warning("MediaPipe PoseLandmarker unavailable (%s); enabling fallback mode.", exc)
        return None, True, f"Pose GLES unavailable in cloud runtime; running fallback analysis."