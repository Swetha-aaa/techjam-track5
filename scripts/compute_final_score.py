"""
Computes Final Score = 0.50 x AUC_clean + 0.50 x AUC_robust, as specified in
the TechJam webinar (slide 13, "Evaluate Like It's the Real World"), for both
the CIFAKE (in-distribution) and SID_Set (cross-generator) robustness runs.

AUC_robust is the mean AUC across all non-clean transform/severity rows --
this single number is your headline evaluation metric for the writeup.

Usage:
    python scripts/compute_final_score.py --matrix outputs/robustness_matrix.csv --name CIFAKE
    python scripts/compute_final_score.py --matrix outputs/robustness_matrix_crossgen.csv --name "SID_Set (cross-generator)"
"""
import argparse
import pandas as pd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    df = pd.read_csv(args.matrix)

    clean_row = df[df["transform"] == "clean"]
    robust_rows = df[df["transform"] != "clean"]

    if clean_row.empty:
        raise SystemExit("no 'clean' row found in this matrix")

    auc_clean = clean_row["auc"].iloc[0]
    auc_robust = robust_rows["auc"].mean()
    final_score = 0.5 * auc_clean + 0.5 * auc_robust

    acc_clean = clean_row["accuracy"].iloc[0]
    acc_robust_mean = robust_rows["accuracy"].mean()
    acc_robust_min = robust_rows["accuracy"].min()
    worst_row = robust_rows.loc[robust_rows["accuracy"].idxmin()]

    label = f" -- {args.name}" if args.name else ""
    print(f"Results{label}")
    print(f"{'='*50}")
    print(f"AUC_clean:              {auc_clean:.4f}")
    print(f"AUC_robust (mean):      {auc_robust:.4f}")
    print(f"FINAL SCORE:            {final_score:.4f}   (0.50 x AUC_clean + 0.50 x AUC_robust)")
    print()
    print(f"Accuracy_clean:         {acc_clean:.4f}")
    print(f"Accuracy_robust (mean): {acc_robust_mean:.4f}")
    print(f"Accuracy_robust (min):  {acc_robust_min:.4f}  (worst: {worst_row['transform']} "
          f"param={worst_row['param']})")