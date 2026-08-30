"""
Splits each unique failing image into one of two categories:
  - "baseline": the model already gets the clean, unperturbed image wrong.
    This is a generalization failure, not a robustness failure -- no amount
    of severity calibration fixes it, since it's wrong before any corruption
    is applied.
  - "corruption-induced": the model gets the clean image right, and only a
    specific transform tips it over. This is the failure mode the
    severity-calibrated decision threshold is actually designed to catch.

Run this against both the in-distribution (CIFAKE) and cross-generator
(SID_Set) error CSVs -- the split between the two categories can differ
sharply by dataset and is informative on its own (see DEVPOST_WRITEUP.md).

Usage:
    python scripts/classify_failure_origin.py --errors outputs/robustness_matrix_errors.csv --name CIFAKE
    python scripts/classify_failure_origin.py --errors outputs/robustness_matrix_crossgen_errors.csv --name "SID_Set (cross-generator)"
"""
import argparse
import pandas as pd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", default=None, help="optional path to save the per-image breakdown CSV")
    args = ap.parse_args()

    # NOTE: use df["transform"], never df.transform -- "transform" is also a
    # built-in DataFrame method, and the attribute-access form silently
    # returns the method instead of the column with no error.
    df = pd.read_csv(args.errors)

    all_paths = set(df["path"])
    clean_wrong_paths = set(df[df["transform"] == "clean"]["path"])
    corruption_only_paths = all_paths - clean_wrong_paths

    label = f" -- {args.name}" if args.name else ""
    print(f"Failure origin breakdown{label}")
    print("=" * 50)
    print(f"unique failing images:                    {len(all_paths)}")
    print(f"  already wrong on the clean image:       {len(clean_wrong_paths)} "
          f"({100 * len(clean_wrong_paths) / len(all_paths):.1f}%)  -- baseline generalization error")
    print(f"  wrong only after a transform is applied: {len(corruption_only_paths)} "
          f"({100 * len(corruption_only_paths) / len(all_paths):.1f}%)  -- genuine robustness failure")
    print()

    baseline_errs = df[(df["path"].isin(clean_wrong_paths)) & (df["transform"] == "clean")]
    print("error type split among baseline (clean-image) failures:")
    print(baseline_errs["error_type"].value_counts().to_string())

    if args.out:
        per_image = df.groupby("path").agg(
            n_error_rows=("transform", "size"),
            n_distinct_transforms=("transform", "nunique"),
        ).reset_index()
        per_image["origin"] = per_image["path"].apply(
            lambda p: "baseline" if p in clean_wrong_paths else "corruption-induced"
        )
        per_image.to_csv(args.out, index=False)
        print(f"\nsaved per-image breakdown to {args.out}")