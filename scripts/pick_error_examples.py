"""
Pulls representative examples from eval_robustness.py's error CSV for the
required Error Analysis Note deliverable -- a curated few per category
instead of scrolling through hundreds of rows by hand.

Usage:
    python scripts/pick_error_examples.py --errors outputs/robustness_matrix_errors.csv
"""
import argparse
import pandas as pd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", default="outputs/robustness_matrix_errors.csv")
    ap.add_argument("--per_category", type=int, default=2)
    args = ap.parse_args()

    df = pd.read_csv(args.errors)
    print(f"total logged errors: {len(df)}")
    print(f"false positives (real flagged as AIGC): {(df.error_type == 'false_positive').sum()}")
    print(f"false negatives (AIGC missed as real):  {(df.error_type == 'false_negative').sum()}")
    print()

    # which transforms cause the most errors -- useful for the writeup's
    # "where does this break down" narrative
    print("errors by transform (most to least):")
    print(df.groupby("transform").size().sort_values(ascending=False).to_string())
    print()

    # pick the most confidently-wrong example per (transform, error_type) --
    # these make the clearest, most explainable examples for the report,
    # since "the model was very sure and very wrong" is more informative
    # than a borderline 0.51 vs 0.49 case.
    print(f"most confident wrong predictions, up to {args.per_category} per (transform, error_type):")
    df["confidence_of_error"] = df.apply(
        lambda r: r.pred_score if r.error_type == "false_positive" else 1 - r.pred_score, axis=1
    )
    picked = (
        df.sort_values("confidence_of_error", ascending=False)
        .groupby(["transform", "error_type"])
        .head(args.per_category)
    )
    for _, row in picked.iterrows():
        print(f"  [{row['error_type']}] transform={row['transform']} param={row['param']} "
              f"pred_score={row['pred_score']:.3f} path={row['path']}")

    picked.to_csv("outputs/error_analysis_examples.csv", index=False)
    print(f"\nsaved {len(picked)} curated examples to outputs/error_analysis_examples.csv")
    print("open a few of these images directly to write the error analysis note.")