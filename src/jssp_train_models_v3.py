"""Train preliminary models using expanded 57-feature set for Dynamic JSSP.

Input: dynamic_jssp_ml_dataset_v2.csv (or another compatible dataset).
Important: split by instance_seed, not by individual rows or instance_id. This keeps
all records generated from a shared random seed in one partition.

This script evaluates classification labels only. Final thesis evaluation must
also compare complete schedules produced by the learned online policy.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib


DEFAULT_TARGET = "best_rule_mean_tardiness"

# These are available state/context features at decision time.
FEATURES = [
    "arrival_min",
    "arrival_max",
    "due_date_factor",
    "num_jobs",
    "num_machines",
    "decision_index",
    "current_time",
    "arrived_jobs",
    "unfinished_arrived_jobs",
    "completed_jobs",
    "remaining_operations_arrived",
    "eligible_operations",
    "busy_machines",
    "idle_machines",
    "jobs_waiting_for_machine",
    "avg_machine_busy_remaining",
    "max_machine_busy_remaining",
    "avg_remaining_work",
    "min_remaining_work",
    "max_remaining_work",
    "avg_due_slack",
    "min_due_slack",
    "max_due_slack",
    "overdue_unfinished_jobs",
    "avg_due_urgency",
    "avg_job_age",
    "avg_eligible_processing_time",
    "min_eligible_processing_time",
    "max_eligible_processing_time",
    "avg_eligible_slack",
    "min_eligible_slack",
    "avg_eligible_critical_ratio",
    "min_eligible_critical_ratio",
    "std_machine_busy_remaining",
    "distinct_candidate_machines",
    "candidate_machine_count_max",
    "candidate_machine_count_std",
    "candidate_processing_std",
    "candidate_processing_median",
    "candidate_processing_q25",
    "candidate_processing_q75",
    "candidate_slack_std",
    "candidate_slack_median",
    "candidate_slack_q25",
    "candidate_slack_q75",
    "candidate_critical_ratio_std",
    "candidate_critical_ratio_median",
    "candidate_critical_ratio_q25",
    "candidate_critical_ratio_q75",
    "candidate_overdue_count",
    "candidate_critical_count",
    "remaining_machine_work_max",
    "remaining_machine_work_std",
    "remaining_machine_work_cv",
    "remaining_machine_work_max_to_mean",
    "next_operation_machine_load_max",
    "next_operation_machine_load_std",
]


def evaluate_model(name, model, x_test, y_test, labels):
    pred = model.predict(x_test)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "macro_f1": f1_score(
            y_test, pred, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_test, pred, average="weighted", zero_division=0
        ),
        "classification_report": classification_report(
            y_test,
            pred,
            labels=labels,
            zero_division=0,
            output_dict=True,
        ),
        "confusion_matrix": confusion_matrix(
            y_test, pred, labels=labels
        ).tolist(),
        "predictions": pred,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="dynamic_jssp_ml_dataset_v2.csv",
        help="Input dataset CSV",
    )
    parser.add_argument(
        "--target",
        default=DEFAULT_TARGET,
        help="Target label column",
    )
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=1405)
    parser.add_argument("--output-dir", default="dynamic_jssp_models_v3")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    required = FEATURES + [args.target, "instance_id", "instance_seed"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Drop incomplete rows, if any, and use only the explicitly declared
    # decision-time feature list. IDs, behavior policy, rollout outcomes,
    # seeds, and all target columns are excluded.
    data = data.dropna(subset=required).copy()
    x = data[FEATURES].astype(float)
    y = data[args.target].astype(str)
    groups = data["instance_seed"].astype(str)
    instance_ids = data["instance_id"].astype(str)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=args.test_size,
        random_state=args.seed,
    )
    train_idx, test_idx = next(splitter.split(x, y, groups=groups))
    x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    groups_test = groups.iloc[test_idx]

    # Explicit leakage guard.
    overlap = set(groups_train).intersection(set(groups_test))
    if overlap:
        raise RuntimeError(f"Instance leakage detected: {sorted(overlap)}")

    labels = sorted(y.unique())
    majority_class = y_train.value_counts().idxmax()
    majority_pred = [majority_class] * len(y_test)

    models = {
        "DecisionTree": DecisionTreeClassifier(
            random_state=args.seed,
            class_weight="balanced",
            max_depth=8,
            min_samples_leaf=5,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150,
            random_state=args.seed,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=1,
        ),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "target": args.target,
        "input_rows": int(len(data)),
        "unique_seed_groups": int(groups.nunique()),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_seed_groups": int(groups_train.nunique()),
        "test_seed_groups": int(groups_test.nunique()),
        "feature_columns": FEATURES,
        "classes": labels,
        "majority_baseline": {
            "class": majority_class,
            "accuracy": accuracy_score(y_test, majority_pred),
            "balanced_accuracy": balanced_accuracy_score(
                y_test, majority_pred
            ),
            "macro_f1": f1_score(
                y_test, majority_pred, average="macro", zero_division=0
            ),
        },
        "models": {},
    }

    print(f"Target: {args.target}")
    print(
        f"Rows: {len(data)} | instances: {groups.nunique()} | "
        f"train: {len(train_idx)} rows/{groups_train.nunique()} seed groups | "
        f"test: {len(test_idx)} rows/{groups_test.nunique()} seed groups"
    )
    print(f"Majority baseline accuracy: {results['majority_baseline']['accuracy']:.4f}")

    for name, model in models.items():
        model.fit(x_train, y_train)
        evaluated = evaluate_model(name, model, x_test, y_test, labels)
        predictions = evaluated.pop("predictions")
        results["models"][name] = evaluated

        model_path = output_dir / f"{name.lower()}_{args.target}.joblib"
        joblib.dump(
            {
                "model": model,
                "features": FEATURES,
                "target": args.target,
                "classes": labels,
            },
            model_path,
        )

        prediction_path = output_dir / f"{name.lower()}_test_predictions.csv"
        pd.DataFrame({
            "instance_id": instance_ids.iloc[test_idx].reset_index(drop=True),
            "instance_seed": groups_test.reset_index(drop=True),
            "actual": y_test.reset_index(drop=True),
            "predicted": predictions,
        }).to_csv(prediction_path, index=False, encoding="utf-8-sig")

        print(
            f"{name}: accuracy={evaluated['accuracy']:.4f}, "
            f"balanced_accuracy={evaluated['balanced_accuracy']:.4f}, "
            f"macro_F1={evaluated['macro_f1']:.4f}, "
            f"weighted_F1={evaluated['weighted_f1']:.4f}"
        )
        print(classification_report(
            y_test, predictions, labels=labels, zero_division=0
        ))

        if name == "RandomForest":
            importance = pd.DataFrame({
                "feature": FEATURES,
                "importance": model.feature_importances_,
            }).sort_values("importance", ascending=False)
            importance.to_csv(
                output_dir / "random_forest_feature_importance.csv",
                index=False,
                encoding="utf-8-sig",
            )

    metrics_path = output_dir / "classification_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    print(f"Metrics saved: {metrics_path.resolve()}")
    print(f"Models and diagnostics saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
