"""
Distinguishes "corruption broke this image" from "this image is just hard,
regardless of corruption" -- per the handoff's known issue that a single
misclassified image can appear 10-15x in the error CSV (once per transform
it fails under), inflating the apparent error count.

Usage:
    python scripts/count_unique_failures.py --errors outputs/robustness_matrix_errors.csv
"""
import argparse
import pandas as pd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", default="outputs/robustness_matrix_errors.csv")
    ap.add_argument("--top_n", type=int, default=15,
                     help="how many worst-offending images to list")
    args = ap.parse_args()

    df = pd.read_csv(args.errors)
    total_rows = len(df)
    unique_images = df["path"].nunique()

    print(f"total error rows (image x transform):        {total_rows}")
    print(f"unique images represented in those errors:    {unique_images}")
    print(f"mean transforms-per-failing-image:            {total_rows / unique_images:.2f}")
    print()

    # per-image failure count, split by how many DISTINCT transforms broke it
    # vs how many total rows (an image can appear >once per transform if
    # multiple severity params of the same transform both broke it)
    per_image = (
        df.groupby("path")
        .agg(
            n_error_rows=("transform", "size"),
            n_distinct_transforms=("transform", "nunique"),
            error_types=("error_type", lambda s: sorted(s.unique())),
            worst_confidence=("pred_score", lambda s: None),  # placeholder, filled below
        )
        .reset_index()
    )

    # recompute confidence_of_error the same way pick_error_examples.py does,
    # so "worst_confidence" is comparable to that script's output
    df["confidence_of_error"] = df.apply(
        lambda r: r.pred_score if r.error_type == "false_positive" else 1 - r.pred_score, axis=1
    )
    worst_conf = df.groupby("path")["confidence_of_error"].max().rename("worst_confidence")
    per_image = per_image.drop(columns="worst_confidence").merge(worst_conf, on="path")

    # classify each image: "chronic" = wrong under most/all transforms tested
    # (likely a genuinely hard image, not a corruption-robustness issue);
    # "corruption-triggered" = wrong under only one or two transforms
    n_transforms_total = df["transform"].nunique()
    per_image["category"] = per_image["n_distinct_transforms"].apply(
        lambda n: "chronic (fails under most/all transforms)"
        if n >= max(2, n_transforms_total - 1)
        else "corruption-triggered (fails under few transforms)"
    )

    print(f"distinct transforms present in this CSV: {n_transforms_total}")
    print()
    print("breakdown:")
    print(per_image["category"].value_counts().to_string())
    print()

    print(f"top {args.top_n} chronic offenders (most transforms broke them):")
    top = per_image.sort_values(
        ["n_distinct_transforms", "worst_confidence"], ascending=[False, False]
    ).head(args.top_n)
    for _, row in top.iterrows():
        print(f"  path={row['path']}  distinct_transforms={row['n_distinct_transforms']}  "
              f"total_rows={row['n_error_rows']}  error_types={row['error_types']}  "
              f"worst_confidence={row['worst_confidence']:.3f}")

    out_path = "outputs/unique_failure_counts.csv"
    per_image.sort_values("n_distinct_transforms", ascending=False).to_csv(out_path, index=False)
    print(f"\nsaved per-image failure breakdown to {out_path}")
    print("use the 'chronic' vs 'corruption-triggered' split for the writeup's error analysis section.")