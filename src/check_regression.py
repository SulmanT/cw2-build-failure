# Fail the pipeline if the new model is worse than the saved baseline
import json
import sys

TOLERANCE = 0.01   # allow a tiny drop (1 point) for random noise


def main(new_path, baseline_path):
    with open(new_path) as f:
        new = json.load(f)
    with open(baseline_path) as f:
        base = json.load(f)

    failed = False
    for metric in ["f1", "pr_auc"]:
        print(f"{metric}: baseline={base[metric]}  new={new[metric]}")
        if new[metric] < base[metric] - TOLERANCE:
            print(f"  REGRESSION: {metric} dropped")
            failed = True

    if failed:
        print("Model is worse than the baseline -> pipeline FAILED")
        sys.exit(1)
    print("Model is as good or better than the baseline -> pipeline PASSED")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
