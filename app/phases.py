from pathlib import Path
import cv2
import numpy as np
from scipy.signal import find_peaks


def _interp_1d(arr: np.ndarray) -> np.ndarray:
    s = np.asarray(arr, dtype=np.float64).copy()
    n = len(s)
    if n == 0:
        return s
    valid = ~np.isnan(s)
    if np.all(valid):
        return s
    if not np.any(valid):
        return np.zeros(n, dtype=np.float64)
    idx = np.arange(n)
    return np.interp(idx, idx[valid], s[valid])


def _smooth_1d(arr: np.ndarray, win: int = 7) -> np.ndarray:
    s = _interp_1d(arr)
    n = len(s)
    if n < 3:
        return s
    k = min(int(win), n if n % 2 == 1 else n - 1)
    if k < 3:
        return s
    return np.convolve(np.pad(s, k // 2, mode="edge"), np.ones(k) / k, mode="valid")


def detect_shot_phases(landmarks: np.ndarray, angles: dict, fps: float = 30.0) -> dict:
    """
    Multiple batting shots aur unke key frames detect karta hai:
    - setup_idx: stance / initial setup frame
    - peak_knee_flex_idx / load_idx: loading / max front knee flex frame
    - impact_idx: estimated impact frame (wrist speed peak)
    - follow_through_idx: post-impact follow-through end frame
    - shots: list of per-shot dicts
    - labels: list[str] of length N
    """
    lm = np.asarray(landmarks, dtype=np.float32)
    n_frames = lm.shape[0]
    fps_safe = float(fps) if fps and fps > 0 else 30.0

    if n_frames == 0:
        return {
            "setup_idx": 0,
            "peak_knee_flex_idx": 0,
            "load_idx": 0,
            "impact_idx": 0,
            "follow_through_idx": 0,
            "shots": [],
            "labels": [],
            "wrist_speed_norm": np.array([], dtype=np.float64),
        }

    if n_frames < 5:
        mid = n_frames - 1
        return {
            "setup_idx": 0,
            "peak_knee_flex_idx": 0,
            "load_idx": 0,
            "impact_idx": mid,
            "follow_through_idx": mid,
            "shots": [
                {
                    "shot_id": 1,
                    "setup_idx": 0,
                    "peak_knee_flex_idx": 0,
                    "load_idx": 0,
                    "impact_idx": mid,
                    "follow_through_idx": mid,
                }
            ],
            "labels": ["Stance"] * n_frames,
            "wrist_speed_norm": np.zeros(n_frames, dtype=np.float64),
        }

    torso_len = _interp_1d(angles.get("torso_length_px", np.full(n_frames, 200.0)))
    torso_len = np.where(torso_len > 20.0, torso_len, 200.0)

    lx = _interp_1d(lm[:, 15, 0])
    ly = _interp_1d(lm[:, 15, 1])
    rx = _interp_1d(lm[:, 16, 0])
    ry = _interp_1d(lm[:, 16, 1])

    v_left = np.hypot(np.gradient(lx), np.gradient(ly)) / torso_len
    v_right = np.hypot(np.gradient(rx), np.gradient(ry)) / torso_len
    wrist_speed_sm = _smooth_1d(np.maximum(v_left, v_right), win=7)

    peak_val = float(np.max(wrist_speed_sm)) if len(wrist_speed_sm) else 0.0
    base_val = float(np.percentile(wrist_speed_sm, 25)) if len(wrist_speed_sm) else 0.0
    height_thresh = max(base_val * 1.4, peak_val * 0.35)

    min_dist = max(1, int(0.8 * fps_safe))
    peaks, _ = find_peaks(wrist_speed_sm, distance=min_dist, height=height_thresh)

    if len(peaks) == 0:
        margin = max(1, int(0.05 * n_frames))
        fallback_imp = int(np.argmax(wrist_speed_sm[margin : max(margin + 1, n_frames - margin)])) + margin
        peaks = np.array([fallback_imp], dtype=int)

    front_knee_arr = _interp_1d(angles.get("front_knee", np.full(n_frames, 140.0)))
    low_thresh = max(base_val * 1.2, peak_val * 0.22)

    shots = []
    prev_end = 0

    for idx_i, imp_raw in enumerate(peaks):
        imp_idx = int(np.clip(imp_raw, 0, n_frames - 1))
        next_imp = int(peaks[idx_i + 1]) if idx_i + 1 < len(peaks) else n_frames - 1

        pre_start = prev_end
        pre_end = max(pre_start + 1, imp_idx)
        pre_speeds = wrist_speed_sm[pre_start:pre_end]
        setup_idx = int(pre_start + int(np.argmin(pre_speeds))) if len(pre_speeds) > 0 else pre_start

        load_win_start = max(setup_idx, imp_idx - max(2, int(0.5 * fps_safe)))
        load_win_end = max(load_win_start + 1, imp_idx)
        knee_slice = front_knee_arr[load_win_start:load_win_end]
        if len(knee_slice) > 0 and not np.all(np.isnan(knee_slice)):
            load_idx = int(load_win_start + int(np.nanargmin(knee_slice)))
        else:
            load_idx = int(np.clip(imp_idx - max(1, int(0.2 * fps_safe)), 0, n_frames - 1))

        ft_limit = min(n_frames - 1, next_imp - 1 if idx_i + 1 < len(peaks) else n_frames - 1, imp_idx + max(4, int(0.8 * fps_safe)))
        ft_idx = max(imp_idx, ft_limit)
        for f_i in range(min(n_frames - 1, imp_idx + 1), max(imp_idx + 1, ft_limit + 1)):
            if wrist_speed_sm[f_i] <= low_thresh:
                ft_idx = f_i
                break

        shots.append(
            {
                "shot_id": idx_i + 1,
                "setup_idx": int(setup_idx),
                "peak_knee_flex_idx": int(load_idx),
                "load_idx": int(load_idx),
                "impact_idx": int(imp_idx),
                "follow_through_idx": int(ft_idx),
            }
        )
        prev_end = max(imp_idx + 1, ft_idx)

    # Primary shot = highest wrist speed impact peak
    primary_shot = max(shots, key=lambda s: float(wrist_speed_sm[s["impact_idx"]]))

    labels = ["Stance"] * n_frames
    for sh in shots:
        sid = sh["shot_id"]
        s_i = sh["setup_idx"]
        l_i = sh["load_idx"]
        m_i = sh["impact_idx"]
        f_i = sh["follow_through_idx"]

        for i in range(max(0, s_i), min(n_frames, l_i)):
            labels[i] = f"Shot {sid}: Load"
        for i in range(max(0, l_i), min(n_frames, m_i)):
            labels[i] = f"Shot {sid}: Downswing"
        if 0 <= m_i < n_frames:
            labels[m_i] = f"Shot {sid}: IMPACT"
        for i in range(max(0, m_i + 1), min(n_frames, f_i + 1)):
            labels[i] = f"Shot {sid}: Follow-Through"

    return {
        "setup_idx": primary_shot["setup_idx"],
        "peak_knee_flex_idx": primary_shot["peak_knee_flex_idx"],
        "load_idx": primary_shot["load_idx"],
        "impact_idx": primary_shot["impact_idx"],
        "follow_through_idx": primary_shot["follow_through_idx"],
        "shots": shots,
        "labels": labels,
        "wrist_speed_norm": wrist_speed_sm,
    }


def save_impact_snapshot(
    video_path: str,
    impact_idx: int,
    out_img_path: str = "outputs/impact_frame.png",
) -> str:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video open nahi ho paayi: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target = int(np.clip(impact_idx, 0, max(0, total - 1)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(f"Impact frame {target} read nahi ho paaya.")

    Path(out_img_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.putText(
        frame,
        f"IMPACT FRAME #{target}",
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(out_img_path, frame)
    return out_img_path