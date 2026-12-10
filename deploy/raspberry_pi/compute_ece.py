"""Expected Calibration Error (ECE) evaluation script.

Computes ECE, MCE, Brier Score, rejection statistics, and an
accuracy-coverage trade-off table across multiple MSP thresholds.

**IMPORTANT:** This script now uses the EXACT same dataset-loading
logic as the VBLL training notebook (vblllayer.ipynb):
  - IDRiD: all images under train/validation/test/{0..4}
  - APTOS: ONLY train_1.csv, images from train_images/train_images/
  - ODIR:  healthy images capped at 1000 (seed=42)
  - Split: 70/15/15 stratified by grade, seed=42
This produces a 667-image test set matching the notebook.

Run on Kaggle (where datasets live) or locally if datasets are present:
    python compute_ece.py --models models --data-root /path/to/datasets

Outputs:
    - ECE, MCE, Brier Score to console
    - Rejection rate at 70% MSP threshold
    - Accuracy-coverage trade-off table (MSP 0.5 to 0.9)
    - Reliability diagram saved as reliability_diagram.png
    - Results JSON saved as reliability_diagram.json
"""
import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ─── Paths (edit for your environment) ───────────────────────────────
# These default to Kaggle paths; override with --data-root for local
KAGGLE_IDRID = Path("/kaggle/input/datasets/lakshmiprathik/idrid-516/IDRiD")
KAGGLE_APTOS = Path("/kaggle/input/datasets/mariaherrerot/aptos2019")
KAGGLE_ODIR = Path("/kaggle/input/datasets/lakshmiprathik/odir-5k/ODIR-5K")

# ─── Constants (must match training notebook) ────────────────────────
IMG_SIZE = 224
SEED = 42
ODIR_CAP = 1000
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
GRADE_NAMES = {0: "No DR", 1: "Mild NPDR", 2: "Moderate NPDR", 3: "Severe NPDR", 4: "Proliferative DR"}
PREDICT_PASSES = 30
NUM_BINS = 15
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# MSP thresholds for the accuracy-coverage trade-off table (Reviewer 3)
MSP_THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.90]


# ─── Preprocessing (same as training) ────────────────────────────────
def crop_square(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > 7
    if mask.sum() > 100:
        ys, xs = np.where(mask)
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), np.uint8)
    y, x = (s - h) // 2, (s - w) // 2
    canvas[y:y + h, x:x + w] = img
    return canvas


def preprocess(path, size=224):
    img = cv2.imread(str(path))
    if img is None:
        return np.zeros((size, size, 3), np.uint8)
    img = crop_square(img)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def to_tensor(img_bgr):
    x = img_bgr[..., ::-1].astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


# ─── Dataset loading (EXACT match to vblllayer.ipynb) ────────────────
def all_images(root):
    return [p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]


def find_default_data_root():
    """Look for standard dataset directories in common locations."""
    candidates = [
        Path("."),
        Path(".."),
        Path("../.."),
        Path("c:/Users/Prath/DR_KAGGLE"),
        Path("/kaggle/input/datasets/lakshmiprathik"),
    ]
    for c in candidates:
        if (c / "IDRiD").exists() or (c / "APTOS").exists() or (c / "idrid-516").exists():
            return c.resolve()
    return None


def build_dataset(idrid_root, aptos_root, odir_root):
    """Reproduce the EXACT dataset + split from vblllayer.ipynb.

    Key difference from previous version: APTOS loads ONLY from
    train_1.csv (not all *.csv files), matching the notebook exactly.
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split

    rows = []

    # 1. IDRiD — same as notebook Cell 4: idrid_rows()
    idrid_path = Path(idrid_root)
    if idrid_path.exists():
        for split in ["train", "validation", "test"]:
            for grade in range(5):
                folder = idrid_path / split / str(grade)
                if folder.exists():
                    for p in all_images(folder):
                        rows.append({"path": str(p), "grade": grade, "source": "idrid"})

    # 2. APTOS — ONLY train_1.csv, matching notebook Cell 4: aptos_rows()
    aptos_path = Path(aptos_root)
    aptos_csv = aptos_path / "train_1.csv"
    aptos_img_dir = aptos_path / "train_images" / "train_images"

    if aptos_csv.exists() and aptos_img_dir.exists():
        aptos_df = pd.read_csv(aptos_csv)
        print(f"APTOS: loading from train_1.csv ({len(aptos_df)} rows)")
        matched = 0
        for row in aptos_df.itertuples(index=False):
            image_id = str(row.id_code)
            candidates = [
                aptos_img_dir / f"{image_id}.png",
                aptos_img_dir / f"{image_id}.jpg",
                aptos_img_dir / f"{image_id}.jpeg",
            ]
            image_path = next((p for p in candidates if p.exists()), None)
            if image_path is not None:
                rows.append({"path": str(image_path), "grade": int(row.diagnosis), "source": "aptos"})
                matched += 1
        print(f"APTOS: {matched} images matched")
    elif aptos_path.exists():
        # Fallback: try train_1.csv in slightly different locations
        alt_csv = None
        for cand in [aptos_path / "train_1.csv", aptos_path / "train.csv"]:
            if cand.exists():
                alt_csv = cand
                break
        alt_img = None
        for cand in [aptos_path / "train_images" / "train_images",
                      aptos_path / "train_images",
                      aptos_path / "images"]:
            if cand.exists() and cand.is_dir():
                alt_img = cand
                break
        if alt_csv and alt_img:
            aptos_df = pd.read_csv(alt_csv)
            id_col = next((c for c in ["id_code", "image_id", "id"] if c in aptos_df.columns), None)
            diag_col = next((c for c in ["diagnosis", "grade", "label"] if c in aptos_df.columns), None)
            if id_col and diag_col:
                matched = 0
                for row in aptos_df.itertuples(index=False):
                    image_id = str(getattr(row, id_col))
                    for ext in [".png", ".jpg", ".jpeg"]:
                        p = alt_img / f"{image_id}{ext}"
                        if p.exists():
                            rows.append({"path": str(p), "grade": int(getattr(row, diag_col)), "source": "aptos"})
                            matched += 1
                            break
                print(f"APTOS (fallback): {matched} images matched from {alt_csv.name}")

    # 3. ODIR (capped healthy) — same as notebook Cell 4: odir_rows()
    odir_path = Path(odir_root)
    if odir_path.exists():
        odir_imgs = all_images(odir_path)
        print(f"ODIR: {len(odir_imgs)} healthy images found")
        if len(odir_imgs) > ODIR_CAP:
            idx = np.random.RandomState(SEED).choice(len(odir_imgs), size=ODIR_CAP, replace=False)
            odir_imgs = [odir_imgs[i] for i in idx]
        for p in odir_imgs:
            rows.append({"path": str(p), "grade": 0, "source": "odir"})
        print(f"ODIR: {len(odir_imgs)} healthy images used (cap={ODIR_CAP})")

    if not rows:
        raise RuntimeError(
            f"No images found!\n"
            f"Searched locations:\n"
            f"  - IDRiD: {idrid_root} (exists: {Path(idrid_root).exists()})\n"
            f"  - APTOS: {aptos_root} (exists: {Path(aptos_root).exists()})\n"
            f"  - ODIR:  {odir_root} (exists: {Path(odir_root).exists()})\n\n"
            f"Please run with: python compute_ece.py --data-root c:\\Users\\Prath\\DR_KAGGLE"
        )

    df = pd.DataFrame(rows).drop_duplicates(subset="path").reset_index(drop=True)
    df["grade"] = df["grade"].astype(int)

    # Stratified split: 70/15/15 with seed=42 (EXACT same as notebook Cell 6)
    train_idx, temp_idx = train_test_split(
        np.arange(len(df)), test_size=0.30, stratify=df["grade"], random_state=SEED
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=df.iloc[temp_idx]["grade"], random_state=SEED
    )

    test_df = df.iloc[test_idx].reset_index(drop=True)
    print(f"\nTotal dataset: {len(df)} images")
    print(f"Train split:   {len(train_idx)} images")
    print(f"Val split:     {len(val_idx)} images")
    print(f"Test split:    {len(test_df)} images")
    print(f"Grade distribution:\n{test_df['grade'].value_counts().sort_index()}")
    return test_df


# ─── ECE computation ─────────────────────────────────────────────────
def compute_ece(confidences, predictions, labels, n_bins=NUM_BINS):
    """Compute Expected Calibration Error with equal-width bins."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_data = []

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        n_in_bin = mask.sum()

        if n_in_bin == 0:
            bin_data.append({"lo": lo, "hi": hi, "n": 0, "acc": 0, "conf": 0, "gap": 0})
            continue

        bin_acc = (predictions[mask] == labels[mask]).mean()
        bin_conf = confidences[mask].mean()
        gap = abs(bin_acc - bin_conf)
        ece += (n_in_bin / len(confidences)) * gap
        mce = max(mce, gap)
        bin_data.append({"lo": lo, "hi": hi, "n": int(n_in_bin), "acc": float(bin_acc),
                         "conf": float(bin_conf), "gap": float(gap)})

    return float(ece), float(mce), bin_data


def compute_brier_score(probs, labels, n_classes=5):
    """Multi-class Brier Score = mean squared error of probability estimates."""
    one_hot = np.eye(n_classes)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


# ─── Accuracy-coverage trade-off table (Reviewer 3, Comment #3) ──────
def compute_accuracy_coverage_table(msp_values, predictions, labels, thresholds=MSP_THRESHOLDS):
    """For each MSP threshold, compute coverage %, accuracy on accepted %, rejection %."""
    table = []
    n = len(labels)
    for thr in thresholds:
        accepted = msp_values >= thr
        n_accepted = int(accepted.sum())
        n_rejected = n - n_accepted
        coverage = n_accepted / n
        rejection = n_rejected / n
        if n_accepted > 0:
            acc = float((predictions[accepted] == labels[accepted]).mean())
        else:
            acc = 0.0
        table.append({
            "msp_threshold": thr,
            "coverage_pct": round(coverage * 100, 2),
            "accuracy_on_accepted_pct": round(acc * 100, 2),
            "rejection_pct": round(rejection * 100, 2),
            "n_accepted": n_accepted,
            "n_rejected": n_rejected,
        })
    return table


# ─── Reliability diagram ─────────────────────────────────────────────
def plot_reliability_diagram(bin_data, ece, mce, output_path):
    """Save reliability diagram as PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available — skipping reliability diagram plot")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Reliability diagram
    bin_confs = [b["conf"] for b in bin_data if b["n"] > 0]
    bin_accs = [b["acc"] for b in bin_data if b["n"] > 0]
    bin_counts = [b["n"] for b in bin_data if b["n"] > 0]

    ax1.bar(bin_confs, bin_accs, width=1.0 / NUM_BINS, alpha=0.6, edgecolor="black",
            color="#06b6d4", label="Model")
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration")
    ax1.set_xlabel("Mean Predicted Confidence", fontsize=12)
    ax1.set_ylabel("Fraction of Correct Predictions", fontsize=12)
    ax1.set_title(f"Reliability Diagram\nECE = {ece:.4f} | MCE = {mce:.4f}", fontsize=13)
    ax1.legend(fontsize=10)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.3)

    # Right: Bin histogram
    bin_edges = [(b["lo"] + b["hi"]) / 2 for b in bin_data]
    bin_ns = [b["n"] for b in bin_data]
    ax2.bar(bin_edges, bin_ns, width=1.0 / NUM_BINS, alpha=0.6, edgecolor="black", color="#3b82f6")
    ax2.set_xlabel("Confidence Bin", fontsize=12)
    ax2.set_ylabel("Number of Samples", fontsize=12)
    ax2.set_title("Sample Distribution Across Bins", fontsize=13)
    ax2.set_xlim(0, 1)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Reliability diagram saved to: {output_path}")


# ─── Main evaluation ─────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="ECE Evaluation — matching VBLL notebook (667 test images)")
    ap.add_argument("--models", default="models", help="Directory with ONNX models + VBLL head")
    ap.add_argument("--data-root", default=None, help="Root directory containing IDRiD/, APTOS/, ODIR-5K/")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--output", default="reliability_diagram.png")
    args = ap.parse_args()

    # Resolve dataset paths
    if args.data_root and args.data_root != "/path/to/datasets":
        root_path = Path(args.data_root)
    else:
        auto_root = find_default_data_root()
        root_path = auto_root if auto_root is not None else Path("c:/Users/Prath/DR_KAGGLE")

    if (root_path / "IDRiD").exists() or (root_path / "APTOS").exists():
        idrid = root_path / "IDRiD"
        aptos = root_path / "APTOS"
        odir = root_path / "ODIR-5K"
    else:
        idrid, aptos, odir = KAGGLE_IDRID, KAGGLE_APTOS, KAGGLE_ODIR

    print(f"Using dataset paths:\n  IDRiD: {idrid}\n  APTOS: {aptos}\n  ODIR:  {odir}")

    # Load models
    models_dir = Path(args.models)
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3

    s2_path = models_dir / "stage2_vbll_fp32.onnx"
    sess = ort.InferenceSession(str(s2_path), sess_options=so, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    head = np.load(models_dir / "vbll_head.npz")
    w_mu = head["w_mu"]
    w_sigma = np.exp(head["w_log_sigma"])
    b_mu = head["b_mu"]
    b_sigma = np.exp(head["b_log_sigma"])

    rng = np.random.default_rng(SEED)

    # Build test dataset (EXACT same as VBLL notebook)
    test_df = build_dataset(idrid, aptos, odir)

    # Run inference on test set
    all_confs = []
    all_preds = []
    all_labels = []
    all_probs = []
    all_msp = []
    all_entropy = []
    all_posterior_std = []  # for 4-criterion rejection
    all_top2_gap = []      # for 4-criterion rejection

    print(f"\nRunning inference on {len(test_df)} test images...")
    for i, row in test_df.iterrows():
        img = preprocess(row["path"], IMG_SIZE)
        x = to_tensor(img)
        outputs = sess.run(None, {input_name: x})
        f = outputs[1][0]  # 1280-d feature embedding

        # 30 posterior weight samples (same as inference.py)
        w = w_mu[None] + w_sigma[None] * rng.standard_normal(
            (PREDICT_PASSES, *w_mu.shape)).astype(np.float32)
        b = b_mu[None] + b_sigma[None] * rng.standard_normal(
            (PREDICT_PASSES, b_mu.shape[0])).astype(np.float32)
        logits = w @ f + b
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        probs = e / e.sum(axis=1, keepdims=True)

        mean_p = probs.mean(axis=0)
        std_p = probs.std(axis=0)
        pred = int(mean_p.argmax())
        conf = float(mean_p.max())
        eps = 1e-10
        entropy = float(-np.sum(mean_p * np.log(mean_p + eps)))

        # Top-2 gap
        sorted_p = np.sort(mean_p)[::-1]
        top2_gap = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) > 1 else 1.0

        # Posterior std of predicted class
        post_std = float(std_p[pred])

        all_confs.append(conf)
        all_preds.append(pred)
        all_labels.append(int(row["grade"]))
        all_probs.append(mean_p)
        all_msp.append(conf)
        all_entropy.append(entropy)
        all_posterior_std.append(post_std)
        all_top2_gap.append(top2_gap)

        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(test_df)}")

    all_confs = np.array(all_confs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_msp = np.array(all_msp)
    all_entropy = np.array(all_entropy)
    all_posterior_std = np.array(all_posterior_std)
    all_top2_gap = np.array(all_top2_gap)

    # ── Compute metrics ──
    accuracy = float((all_preds == all_labels).mean())
    ece, mce, bin_data = compute_ece(all_confs, all_preds, all_labels)
    brier = compute_brier_score(all_probs, all_labels)

    # ── Single-criterion rejection (MSP < 0.70 only) ──
    rejected_msp = all_msp < 0.70
    n_rejected_msp = int(rejected_msp.sum())
    rejection_rate_msp = float(n_rejected_msp / len(all_msp))
    if (~rejected_msp).sum() > 0:
        acc_accepted_msp = float((all_preds[~rejected_msp] == all_labels[~rejected_msp]).mean())
    else:
        acc_accepted_msp = 0.0

    # ── Four-criterion rejection (matching inference.py) ──
    rejected_4crit = (
        (all_msp < 0.70) |
        (all_entropy > 0.5) |
        (all_top2_gap < 0.20) |
        (all_posterior_std > 0.15)
    )
    n_rejected_4crit = int(rejected_4crit.sum())
    rejection_rate_4crit = float(n_rejected_4crit / len(all_msp))
    if (~rejected_4crit).sum() > 0:
        acc_accepted_4crit = float((all_preds[~rejected_4crit] == all_labels[~rejected_4crit]).mean())
    else:
        acc_accepted_4crit = 0.0

    # ── Accuracy-coverage trade-off table ──
    acc_cov_table = compute_accuracy_coverage_table(all_msp, all_preds, all_labels)

    # ── Print results ──
    print("\n" + "=" * 60)
    print("  ECE EVALUATION RESULTS (667-image test set)")
    print("=" * 60)
    print(f"  Test samples:              {len(all_labels)}")
    print(f"  Overall Accuracy:          {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Expected Calibration Error: {ece:.4f}")
    print(f"  Maximum Calibration Error:  {mce:.4f}")
    print(f"  Brier Score:               {brier:.4f}")
    print(f"  ─────────────────────────────────────────")
    print(f"  MSP-only Rejection (MSP<0.70):")
    print(f"    Rejection Rate:          {rejection_rate_msp:.4f} ({rejection_rate_msp*100:.2f}%)")
    print(f"    Accuracy on Accepted:    {acc_accepted_msp:.4f} ({acc_accepted_msp*100:.2f}%)")
    print(f"  ─────────────────────────────────────────")
    print(f"  Four-Criterion Rejection (deployed):")
    print(f"    Rejection Rate:          {rejection_rate_4crit:.4f} ({rejection_rate_4crit*100:.2f}%)")
    print(f"    Accuracy on Accepted:    {acc_accepted_4crit:.4f} ({acc_accepted_4crit*100:.2f}%)")
    print(f"    Coverage:                {(1 - rejection_rate_4crit)*100:.2f}%")
    print("=" * 60)

    # ── Accuracy-Coverage Trade-Off Table ──
    print("\n  Accuracy-Coverage Trade-Off (MSP threshold):")
    print(f"  {'MSP ≥':>8s}  {'Coverage':>10s}  {'Accuracy':>10s}  {'Rejected':>10s}")
    for row in acc_cov_table:
        print(f"  {row['msp_threshold']:>8.2f}  {row['coverage_pct']:>9.2f}%  "
              f"{row['accuracy_on_accepted_pct']:>9.2f}%  {row['rejection_pct']:>9.2f}%")

    # ── Bin details ──
    print("\nCalibration Bins:")
    print(f"  {'Bin':>12s}  {'N':>6s}  {'Acc':>8s}  {'Conf':>8s}  {'Gap':>8s}")
    for b in bin_data:
        if b["n"] > 0:
            print(f"  ({b['lo']:.2f}, {b['hi']:.2f}]  {b['n']:>6d}  {b['acc']:>8.4f}  {b['conf']:>8.4f}  {b['gap']:>8.4f}")

    # ── Save results ──
    results = {
        "test_samples": len(all_labels),
        "accuracy": round(accuracy, 4),
        "ece": round(ece, 4),
        "mce": round(mce, 4),
        "brier_score": round(brier, 4),
        "rejection_msp_only": {
            "threshold": 0.70,
            "rejection_rate": round(rejection_rate_msp, 4),
            "accuracy_on_accepted": round(acc_accepted_msp, 4),
        },
        "rejection_four_criterion": {
            "criteria": "MSP<0.70 OR entropy>0.5 OR top2_gap<0.20 OR posterior_std>0.15",
            "rejection_rate": round(rejection_rate_4crit, 4),
            "accuracy_on_accepted": round(acc_accepted_4crit, 4),
            "coverage": round(1 - rejection_rate_4crit, 4),
        },
        "accuracy_coverage_table": acc_cov_table,
        "bins": bin_data,
    }
    results_path = Path(args.output).with_suffix(".json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    # ── Plot ──
    plot_reliability_diagram(bin_data, ece, mce, args.output)


if __name__ == "__main__":
    main()
