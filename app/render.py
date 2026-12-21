import shutil
import subprocess
from pathlib import Path
import cv2
import numpy as np

# Key skeleton edges in MediaPipe 33-landmark index space
SKELETON_EDGES = [
    (11, 12),  # shoulders
    (11, 13), (13, 15),  # left arm
    (12, 14), (14, 16),  # right arm
    (11, 23), (12, 24),  # torso sides
    (23, 24),  # hips
    (23, 25), (25, 27),  # left leg
    (24, 26), (26, 28),  # right leg
]


def _transcode_h264(temp_path: str, final_path: str) -> str:
    """Agar system mein ffmpeg hai toh H.264 MP4 mein re-encode karta hai."""
    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            temp_path,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            final_path,
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode == 0 and Path(final_path).exists():
            try:
                Path(temp_path).unlink(missing_ok=True)
            except OSError:
                pass
            return final_path
    return temp_path


def render_annotated_video(
    video_path: str,
    landmarks: np.ndarray,
    angles: dict,
    phases: dict,
    out_path: str = "outputs/annotated_shot.mp4",
) -> str:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video open nahi ho paayi: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 24.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    temp_path = str(Path(out_path).with_suffix(".raw.mp4"))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(temp_path, fourcc, fps, (W, H))

    labels = phases.get("labels", [])
    n_frames = len(landmarks)

    # Scale UI cleanly for both portrait (1080x1920) and landscape (1920x1080)
    scale = max(0.65, min(W, H) / 1080.0)
    line_w = max(2, int(round(3 * scale)))
    pt_r = max(4, int(round(6 * scale)))
    font_s = 0.65 * scale
    font_t = max(1, int(round(2 * scale)))

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or idx >= n_frames:
            break

        lm = landmarks[idx]

        # Draw skeleton bones
        for i_a, i_b in SKELETON_EDGES:
            pa, pb = lm[i_a], lm[i_b]
            if not (np.any(np.isnan(pa[:2])) or np.any(np.isnan(pb[:2]))):
                pt_a = (int(round(pa[0])), int(round(pa[1])))
                pt_b = (int(round(pb[0])), int(round(pb[1])))
                cv2.line(frame, pt_a, pt_b, (0, 220, 255), line_w, cv2.LINE_AA)

        # Draw joint points
        for j in range(min(33, len(lm))):
            pj = lm[j]
            if not np.any(np.isnan(pj[:2])):
                cv2.circle(
                    frame,
                    (int(round(pj[0])), int(round(pj[1]))),
                    pt_r,
                    (0, 100, 255),
                    -1,
                    cv2.LINE_AA,
                )

        # Telemetry HUD box (top-left)
        pad = int(14 * scale)
        box_w = int(340 * scale)
        box_h = int(165 * scale)
        overlay = frame.copy()
        cv2.rectangle(overlay, (pad, pad), (pad + box_w, pad + box_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        phase_txt = labels[idx] if idx < len(labels) else "Analyzing"
        fk = angles.get("front_knee", [np.nan])[idx]
        fe = angles.get("front_elbow", [np.nan])[idx]
        tl = angles.get("torso_lean", [np.nan])[idx]
        hk = angles.get("head_knee_x", [np.nan])[idx]

        lines = [
            f"Phase: {phase_txt}",
            f"Front Knee : {fk:.1f} deg" if not np.isnan(fk) else "Front Knee : N/A",
            f"Front Elbow: {fe:.1f} deg" if not np.isnan(fe) else "Front Elbow: N/A",
            f"Torso Lean : {tl:.1f} deg" if not np.isnan(tl) else "Torso Lean : N/A",
            f"Head-Knee X: {hk:.0f} px" if not np.isnan(hk) else "Head-Knee X: N/A",
        ]

        y0 = pad + int(28 * scale)
        step_y = int(28 * scale)
        for k_i, text in enumerate(lines):
            color = (80, 255, 160) if k_i == 0 else (245, 245, 245)
            cv2.putText(
                frame,
                text,
                (pad + int(12 * scale), y0 + k_i * step_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_s,
                color,
                font_t,
                cv2.LINE_AA,
            )

        writer.write(frame)
        idx += 1

    cap.release()
    writer.release()

    return _transcode_h264(temp_path, out_path)