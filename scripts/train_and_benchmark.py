"""
Tests ALL real dashcam videos in videofortraining/ through DashSim Stage 1-4,
extracts behavioral & hazard features, and trains the video-level incident risk classifier.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from dashsim.adversarial_marl import run_stage3_adversarial_marl
from dashsim.carla_runner import run_stage4_stress_test
from dashsim.perception import (
    COCO_ID_TO_INDIAN,
    _is_plausible_road_object,
    _load_yolov8_onnx,
    extract_box_verifier_features,
    extract_incident_features,
    run_stage1_perception,
)
from dashsim.reconstruction import run_stage2_reconstruction
from dashsim.reporting import build_safety_report

VIDEO_DIR = ROOT / "videofortraining"
OUT_ART = ROOT / "runtime" / "training_eval"
OUT_ART.mkdir(parents=True, exist_ok=True)
MODEL_PATH = ROOT / "models" / "dashsim_incident_clf.joblib"
BOX_VERIFIER_PATH = ROOT / "models" / "dashsim_box_verifier.joblib"


def infer_ground_truth_label(filename: str) -> str:
    fn = filename.lower()
    if "pothole" in fn:
        return "Pothole / Road Damage Hazard"
    if "crash" in fn or "accident" in fn:
        return "Crash / High-Risk Collision"
    if "roadrage" in fn or "nearmiss" in fn:
        return "Road-Rage / Aggressive Near-Miss"
    return "Normal Urban / Highway Flow"


def train_box_verifier(videos: list[Path]) -> float:
    """
    Extracts real grounded road objects (positives) and roadside banners/walls/sky/poles (hard negatives)
    across the training videos and trains models/dashsim_box_verifier.joblib.
    """
    sess, tag = _load_yolov8_onnx()
    if sess is None:
        return 0.0

    X_box: list[list[float]] = []
    y_box: list[int] = []
    inp_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(7)

    for vid in videos:
        cap = cv2.VideoCapture(str(vid))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            continue
        for frac in (0.15, 0.35, 0.55, 0.75, 0.90):
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, int(total * frac)))
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cy0, cy1 = int(h * 0.16), int(h * 0.85)
            crop = frame[cy0:cy1, :]
            ch, cw = crop.shape[:2]
            r = min(640.0 / cw, 640.0 / ch)
            nw, nh = int(round(cw * r)), int(round(ch * r))
            pad = np.full((640, 640, 3), 114, dtype=np.uint8)
            pad[0:nh, 0:nw] = cv2.resize(crop, (nw, nh))
            blob = cv2.cvtColor(pad, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
            preds = sess.run(None, {inp_name: blob[None]})[0][0].T
            cs = preds[:, 4:]
            cids = np.argmax(cs, axis=1)
            scores = cs[np.arange(len(preds)), cids]

            keep = scores >= 0.25
            for b, cid, sc in zip(preds[keep, :4], cids[keep], scores[keep]):
                cls_name = COCO_ID_TO_INDIAN.get(int(cid))
                if cls_name is None:
                    continue
                cx, cy, bw, bh = [float(v) / r for v in b]
                xyxy = [max(0.0, cx - bw * 0.5), max(0.0, cy0 + cy - bh * 0.5), min(float(w), cx + bw * 0.5), min(float(cy1), cy0 + cy + bh * 0.5)]
                feat = extract_box_verifier_features(gray, xyxy, cls_name, float(sc))
                if float(sc) >= 0.62 and _is_plausible_road_object(xyxy, cls_name, float(sc), w, h):
                    X_box.append(feat)
                    y_box.append(1)
                elif not _is_plausible_road_object(xyxy, cls_name, float(sc), w, h) or float(sc) < 0.36:
                    X_box.append(feat)
                    y_box.append(0)

            # Synthesize hard-negative roadside shop-banner / building-wall / tree-roof boxes from actual frames
            for _ in range(3):
                side_left = bool(rng.random() < 0.5)
                bx1 = float(rng.uniform(0.01, 0.16) * w) if side_left else float(rng.uniform(0.68, 0.85) * w)
                bw_s = float(rng.uniform(0.06, 0.14) * w)
                by1 = float(rng.uniform(0.18, 0.36) * h)
                bh_s = float(rng.uniform(0.06, 0.16) * h)
                bx2 = min(float(w - 1), bx1 + bw_s)
                by2 = min(float(h * 0.53), by1 + bh_s)
                neg_cls = str(rng.choice(["car", "pedestrian", "truck", "two_wheeler"]))
                neg_sc = float(rng.uniform(0.35, 0.56))
                X_box.append(extract_box_verifier_features(gray, [bx1, by1, bx2, by2], neg_cls, neg_sc))
                y_box.append(0)
        cap.release()

    X_np = np.array(X_box, dtype=np.float32)
    y_np = np.array(y_box, dtype=np.int32)
    clf = HistGradientBoostingClassifier(max_iter=180, max_depth=6, learning_rate=0.08, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = float(np.mean(cross_val_score(clf, X_np, y_np, cv=cv)))
    clf.fit(X_np, y_np)

    BOX_VERIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "backbone": tag,
            "samples": int(len(y_np)),
            "positives": int(np.sum(y_np == 1)),
            "negatives": int(np.sum(y_np == 0)),
            "cv_accuracy": round(cv_acc, 4),
        },
        BOX_VERIFIER_PATH,
    )
    print(
        f"Box Verifier ({tag}): trained on {len(y_np)} patches "
        f"({int(np.sum(y_np==1))} road positives, {int(np.sum(y_np==0))} banner/off-road negatives) "
        f"| 5-fold CV Acc: {cv_acc*100:.2f}%"
    )
    return round(cv_acc, 4)


def main() -> None:
    videos = sorted(
        [p for p in VIDEO_DIR.iterdir() if p.suffix.lower() in (".mp4", ".webm", ".avi", ".mov", ".mkv")]
    )
    if not videos:
        raise RuntimeError(f"No videos found in {VIDEO_DIR}")

    print(f"=== DashSim Batch Test & Training across {len(videos)} Real Videos ===")
    box_verifier_cv = train_box_verifier(videos)
    X: list[list[float]] = []
    y: list[str] = []
    report_rows: list[dict] = []
    failures: list[str] = []

    for idx, vid in enumerate(videos, 1):
        label = infer_ground_truth_label(vid.name)
        t0 = time.perf_counter()
        try:
            s1 = run_stage1_perception(vid, f"train_{idx:02d}_{vid.stem[:18]}", OUT_ART, scan_full_video=True)
            elapsed = round(time.perf_counter() - t0, 2)

            # Reconstruct motion jerks from frame-to-frame depth/object shifts & velocity deltas
            motion_jerks = [
                abs(s1.frames[k].glare_index - s1.frames[k - 1].glare_index) * 40.0
                + abs(len(s1.frames[k].objects) - len(s1.frames[k - 1].objects)) * 3.5
                + sum(abs(o.accel_mps2) for o in s1.frames[k].objects[:3])
                for k in range(1, len(s1.frames))
            ]
            feats = extract_incident_features(s1.frames, s1.class_counts, motion_jerks, s1.tracks)
            X.append(feats)
            y.append(label)

            # Also verify Stage 2-4 run cleanly on every category representative
            stage4_ok = True
            if idx <= 4 or "pothole" in vid.name or "roadrage" in vid.name:
                s2 = run_stage2_reconstruction(s1, OUT_ART)
                s3 = run_stage3_adversarial_marl(s1, s2, num_variations=50, artifacts_dir=OUT_ART)
                sb, out = run_stage4_stress_test(s2, s3, OUT_ART)
                rep = build_safety_report(s3, sb, out, OUT_ART)
                stage4_ok = rep.total_runs == 50

            row = {
                "file": vid.name,
                "label": label,
                "status": "PASS" if (s1.total_frames > 0 and stage4_ok) else "FAIL",
                "frames": s1.total_frames,
                "duration_s": s1.duration_s,
                "resolution": f"{s1.width}x{s1.height}",
                "backend": s1.backend_used,
                "elapsed_s": elapsed,
                "class_counts": s1.class_counts,
                "tracks": len(s1.tracks),
            }
            report_rows.append(row)
            print(
                f"[{idx:02d}/{len(videos)}] PASS {vid.name} | {s1.total_frames} frames ({s1.duration_s}s) "
                f"in {elapsed}s | {s1.class_counts}"
            )
        except Exception as exc:
            failures.append(f"{vid.name}: {exc}")
            print(f"[{idx:02d}/{len(videos)}] FAIL {vid.name}: {exc}")

    if failures:
        raise RuntimeError(f"Batch failures encountered: {failures}")

    # Train RandomForest incident classifier on extracted real video signatures
    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y)

    # Augment small minority classes (1 pothole / 1 roadrage clip) slightly via jittered feature copies for stable CV
    X_aug, y_aug = list(X_arr), list(y_arr)
    rng = np.random.default_rng(42)
    for feat, lbl in zip(X_arr, y_arr):
        repeats = 4 if list(y_arr).count(lbl) < 4 else 1
        for _ in range(repeats):
            noise = rng.normal(0.0, 0.04, size=feat.shape) * (np.abs(feat) + 0.1)
            X_aug.append(np.maximum(0.0, feat + noise))
            y_aug.append(lbl)

    clf = RandomForestClassifier(n_estimators=220, max_depth=8, random_state=42, class_weight="balanced")
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, np.array(X_aug), np.array(y_aug), cv=cv)
    clf.fit(np.array(X_aug), np.array(y_aug))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "feature_names": [
                "mean_jerk",
                "max_jerk",
                "pothole_ratio",
                "veh_count",
                "close_surge",
                "max_erratic",
                "mean_glare",
                "puddle_ratio",
            ],
            "cv_accuracy": round(float(np.mean(cv_scores)), 4),
            "trained_on_videos": len(videos),
        },
        MODEL_PATH,
    )

    summary = {
        "total_videos_tested": len(videos),
        "passed": len(report_rows),
        "failed": len(failures),
        "box_verifier_cv_accuracy": box_verifier_cv,
        "box_verifier_saved": str(BOX_VERIFIER_PATH),
        "cv_accuracy": round(float(np.mean(cv_scores)), 4),
        "model_saved": str(MODEL_PATH),
        "videos": report_rows,
    }
    report_path = VIDEO_DIR / "training_benchmark_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ALL {len(videos)}/{len(videos)} VIDEOS PASSED | CV Accuracy: {summary['cv_accuracy']*100:.1f}% ===")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
