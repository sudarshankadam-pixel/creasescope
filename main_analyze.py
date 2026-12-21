import argparse
from collections import Counter
from pathlib import Path
import cv2

from modules.feature_extractor import (
    compute_stance_features,
    evaluate_deviations,
    load_standards,
)
from modules.overlay_renderer import (
    build_standard_keypoints,
    draw_dual_stance_overlay,
)
from modules.pdf_report_generator import generate_stance_summary_pdf
from modules.pose_extractor import PoseExtractor
from modules.video_extractor import extract_frames


def main():
    parser = argparse.ArgumentParser(description="AI Cricket Batting Stance Analyzer")
    parser.add_argument("--video", required=True, help="Path to input batting video")
    parser.add_argument("--config", default="config/stance_standards.yaml")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--sample-every", type=int, default=2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    keyframes_dir = out_dir / "keyframe_comparisons"
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    standards = load_standards(args.config)
    target_ratio = float(
        standards.get("ankle_width_ratio", {}).get("target", 1.35)
    )

    pose = PoseExtractor()
    writer = None
    analyzed_frames = 0
    clean_frames = 0
    deviation_counts = Counter()
    keyframe_paths = []
    updates_log = [f"Loaded standards from {args.config}"]

    try:
        for frame_idx, ts, frame in extract_frames(args.video, sample_every_n=args.sample_every):
            h, w = frame.shape[:2]
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(out_dir / "annotated_video.mp4"),
                    fourcc,
                    15.0,
                    (w, h),
                )

            actual_kp = pose.extract(frame)
            if actual_kp is None:
                writer.write(frame)
                continue

            analyzed_frames += 1
            features = compute_stance_features(actual_kp)
            deviations = evaluate_deviations(features, standards)
            if not deviations:
                clean_frames += 1
            else:
                deviation_counts.update(deviations)

            standard_kp = build_standard_keypoints(actual_kp, target_ankle_ratio=target_ratio)
            annotated = draw_dual_stance_overlay(frame, actual_kp, standard_kp, deviations)
            writer.write(annotated)

            if len(keyframe_paths) < 4 and (frame_idx == 0 or deviations):
                kf_path = keyframes_dir / f"frame_{frame_idx:04d}_{ts:.2f}s.png"
                cv2.imwrite(str(kf_path), annotated)
                keyframe_paths.append(str(kf_path))
    finally:
        pose.close()
        if writer is not None:
            writer.release()

    accuracy_pct = round((clean_frames / analyzed_frames) * 100, 1) if analyzed_frames else 0.0
    summary_stats = {
        "Video": Path(args.video).name,
        "Analyzed Frames": analyzed_frames,
        "Stance Accuracy (%)": accuracy_pct,
        "Top Deviations": dict(deviation_counts.most_common(5)) or "None",
    }

    pdf_path = generate_stance_summary_pdf(
        output_pdf_path=str(out_dir / "stance_summary_report.pdf"),
        session_title=Path(args.video).stem,
        summary_stats=summary_stats,
        updates_log=updates_log,
        keyframe_images=keyframe_paths,
    )
    print(f"Done. Video: {out_dir / 'annotated_video.mp4'} | PDF: {pdf_path}")


if __name__ == "__main__":
    main()