import argparse
import json
from pathlib import Path

from app.angles import compute_batting_angles
from app.phases import detect_shot_phases
from app.pose import extract_pose
from app.render import render_annotated_video
from app.report import generate_shot_report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--handedness", default="right", choices=["right", "left"])
    p.add_argument("--out-video", default="outputs/annotated_shot.mp4")
    p.add_argument("--out-report", default="outputs/shot_report.json")
    a = p.parse_args()

    lm, fps, sz = extract_pose(a.video)
    ang = compute_batting_angles(lm, handedness=a.handedness)
    ph = detect_shot_phases(lm, ang, fps=fps)
    vid = render_annotated_video(a.video, lm, ang, ph, out_path=a.out_video)
    rep = generate_shot_report(ang, ph, fps=fps)
    rep["video_info"] = {
        "input_video": a.video,
        "output_video": vid,
        "frames": int(len(lm)),
        "resolution": {"width": sz[0], "height": sz[1]},
    }

    Path(a.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_report).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved video:", vid)
    print("Saved report:", a.out_report)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()