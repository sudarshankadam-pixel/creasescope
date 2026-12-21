import numpy as np


def _window_metric(arr: np.ndarray | None, center_idx: int, half_win: int = 2) -> float | None:
    if arr is None:
        return None
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return None
    c = int(np.clip(center_idx, 0, a.size - 1))
    lo = max(0, c - half_win)
    hi = min(a.size, c + half_win + 1)
    vals = a[lo:hi]
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return None
    return round(float(np.nanmedian(vals)), 2)


def _build_shot_feedback(metrics: dict) -> list[str]:
    notes: list[str] = []
    fk = metrics.get("front_knee_deg")
    fe = metrics.get("front_elbow_deg")
    tl = metrics.get("torso_lean_deg")
    hk = metrics.get("head_over_knee_norm")

    if fk is not None:
        if fk < 115:
            notes.append(f"Front knee impact window mein kaafi bend hai ({fk} deg) - base/drive balance check karo.")
        elif fk > 170:
            notes.append(f"Front knee impact window mein kaafi straight/locked hai ({fk} deg) - thoda flex rakho.")
        else:
            notes.append(f"Front knee impact window mein balanced range mein hai ({fk} deg).")

    if fe is not None and fe < 110:
        notes.append(f"Front elbow impact par tight/bent hai ({fe} deg) - bat swing extension check karo.")

    if tl is not None and tl > 35:
        notes.append(f"Torso lean kaafi zyada hai ({tl} deg) - head aur posture stability par dhyaan do.")

    if hk is not None:
        if hk < -0.25:
            notes.append(f"Head front knee ke peeche lag raha hai ({hk}) - weight transfer aur head position check karo.")
        elif hk > 0.35:
            notes.append(f"Head front knee se kaafi aage nikal raha hai ({hk}) - over-reach/balance check karo.")

    return notes


def generate_shot_report(angles: dict, phases: dict, fps: float = 24.0) -> dict:
    """Multi-shot aur primary shot metrics + feedback report banata hai."""
    raw_shots = phases.get("shots")
    if not raw_shots:
        raw_shots = [
            {
                "shot_id": 1,
                "setup_idx": int(phases.get("setup_idx", 0)),
                "peak_knee_flex_idx": int(phases.get("peak_knee_flex_idx", phases.get("load_idx", 0))),
                "load_idx": int(phases.get("load_idx", 0)),
                "impact_idx": int(phases.get("impact_idx", 0)),
                "follow_through_idx": int(phases.get("follow_through_idx", 0)),
            }
        ]

    formatted_shots = []
    for i, sh in enumerate(raw_shots, start=1):
        imp = int(sh.get("impact_idx", 0))
        metrics = {
            "front_knee_deg": _window_metric(angles.get("front_knee"), imp, half_win=2),
            "front_elbow_deg": _window_metric(angles.get("front_elbow"), imp, half_win=2),
            "torso_lean_deg": _window_metric(angles.get("torso_lean"), imp, half_win=2),
            "head_over_knee_norm": _window_metric(angles.get("head_over_knee"), imp, half_win=2),
            "head_knee_x_px": _window_metric(angles.get("head_knee_x"), imp, half_win=2),
        }
        formatted_shots.append(
            {
                "shot_id": int(sh.get("shot_id", i)),
                "key_frames": {
                    "setup": int(sh.get("setup_idx", 0)),
                    "load": int(sh.get("load_idx", sh.get("peak_knee_flex_idx", 0))),
                    "impact": imp,
                    "follow_through": int(sh.get("follow_through_idx", imp)),
                },
                "impact_metrics": metrics,
                "feedback": _build_shot_feedback(metrics),
            }
        )

    primary_idx = int(phases.get("impact_idx", formatted_shots[0]["key_frames"]["impact"]))
    primary_shot = min(
        formatted_shots,
        key=lambda item: abs(item["key_frames"]["impact"] - primary_idx),
    )

    return {
        "fps": round(float(fps), 2),
        "total_shots": len(formatted_shots),
        "primary_shot": primary_shot,
        "shots": formatted_shots,
        "key_frames": primary_shot["key_frames"],
        "impact_metrics": primary_shot["impact_metrics"],
        "feedback": primary_shot["feedback"],
    }