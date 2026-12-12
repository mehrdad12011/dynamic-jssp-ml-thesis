"""Evaluate trained ML dispatching policies on held-out Dynamic JSSP instances.

This evaluates complete schedules, not only classification accuracy.
The held-out instance split is recreated using the same GroupShuffleSplit
settings as jssp_train_models_v1.py.
"""

import argparse
import csv
import statistics
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import jssp_dynamic_v1 as jssp
import jssp_dynamic_ml_dataset_v4 as ml_data
from jssp_train_models_v3 import FEATURES


def run_ml_policy(problem, bundle):
    model = bundle["model"]
    features = bundle["features"]
    jobs = problem["jobs"]

    state = {
        "current_time": 0,
        "next_operation": {job: 0 for job in jobs},
        "job_ready": dict(problem["release_times"]),
        "machine_free": {
            machine
            for ops in jobs.values()
            for machine, _duration in ops
        },
        "schedule": [],
    }
    # Correct machine availability dictionary (all machines initially idle).
    state["machine_free"] = {machine: 0 for machine in state["machine_free"]}
    chosen_rules = Counter()
    total_ops = sum(len(ops) for ops in jobs.values())
    decision_index = 0

    while sum(state["next_operation"].values()) < total_ops:
        candidates = ml_data.get_candidates(problem, state)
        if not candidates:
            future_events = []
            for job, ops in jobs.items():
                idx = state["next_operation"][job]
                if idx >= len(ops):
                    continue
                machine, _duration = ops[idx]
                earliest = max(
                    problem["release_times"][job],
                    state["job_ready"][job],
                    state["machine_free"][machine],
                )
                if earliest > state["current_time"]:
                    future_events.append(earliest)
            if not future_events:
                raise RuntimeError("No future event found in ML policy")
            state["current_time"] = min(future_events)
            continue

        decision_index += 1
        feature_values = ml_data.state_features(problem, state, candidates)
        feature_values.update(problem["_context"])
        feature_values["decision_index"] = decision_index
        x = pd.DataFrame(
            [[feature_values[column] for column in features]],
            columns=features,
        )
        selected_rule = str(model.predict(x)[0])
        if selected_rule not in jssp.RULES:
            raise ValueError(f"Model predicted unknown rule: {selected_rule}")
        chosen_rules[selected_rule] += 1

        selected = min(
            candidates,
            key=lambda candidate: ml_data.dispatch_priority(
                problem, state, candidate, selected_rule
            ),
        )
        job, op_idx, machine, duration = selected
        start = state["current_time"]
        end = start + duration
        state["schedule"].append({
            "job": job,
            "operation": op_idx + 1,
            "machine": machine,
            "start": start,
            "end": end,
            "duration": duration,
            "release_time": problem["release_times"][job],
            "due_date": problem["due_dates"][job],
        })
        state["job_ready"][job] = end
        state["machine_free"][machine] = end
        state["next_operation"][job] += 1

    completion = {
        job: max(op["end"] for op in state["schedule"] if op["job"] == job)
        for job in jobs
    }
    tardiness = {
        job: max(0, completion[job] - problem["due_dates"][job])
        for job in jobs
    }
    flow = {
        job: completion[job] - problem["release_times"][job]
        for job in jobs
    }
    tardy_count = sum(value > 0 for value in tardiness.values())
    result = {
        "operations": sorted(
            state["schedule"],
            key=lambda x: (x["start"], x["machine"], x["job"]),
        ),
        "job_completion_times": completion,
        "makespan": max(op["end"] for op in state["schedule"]),
        "mean_tardiness": statistics.mean(tardiness.values()),
        "total_tardiness": sum(tardiness.values()),
        "tardy_jobs": tardy_count,
        "tardy_percentage": 100.0 * tardy_count / len(jobs),
        "mean_flow_time": statistics.mean(flow.values()),
        "total_flow_time": sum(flow.values()),
    }
    jssp.validate_dynamic_schedule(problem, result)
    return result, chosen_rules


def recreate_test_instances(dataset_path, target, test_size, seed):
    data = pd.read_csv(dataset_path)
    required = FEATURES + [target, "instance_id", "instance_seed"]
    data = data.dropna(subset=required).copy()
    x = data[FEATURES].astype(float)
    y = data[target].astype(str)
    groups = data["instance_seed"].astype(str)

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=seed
    )
    train_idx, test_idx = next(splitter.split(x, y, groups=groups))
    test_seed_ids = set(groups.iloc[test_idx].unique())
    test_ids = sorted(
        data.loc[groups.isin(test_seed_ids), "instance_id"].astype(str).unique()
    )

    instances = []
    for instance_id in test_ids:
        row = data.loc[data["instance_id"] == instance_id].iloc[0]
        problem = jssp.generate_dynamic_problem(
            num_jobs=int(row["num_jobs"]),
            num_machines=int(row["num_machines"]),
            seed=int(row["instance_seed"]),
            interarrival_min=int(row["arrival_min"]),
            interarrival_max=int(row["arrival_max"]),
            due_date_factor=float(row["due_date_factor"]),
        )
        problem["_context"] = {
            "arrival_min": int(row["arrival_min"]),
            "arrival_max": int(row["arrival_max"]),
            "due_date_factor": float(row["due_date_factor"]),
            "num_jobs": int(row["num_jobs"]),
            "num_machines": int(row["num_machines"]),
        }
        instances.append((instance_id, problem))
    return instances


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dynamic_jssp_ml_dataset_v2.csv")
    parser.add_argument("--model-dir", default="dynamic_jssp_models_v3")
    parser.add_argument("--target", default="best_rule_mean_tardiness")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=1405)
    parser.add_argument("--output", default="dynamic_jssp_models_v3/online_policy_results.csv")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    model_bundles = {
        "ML_DecisionTree": joblib.load(
            model_dir / f"decisiontree_{args.target}.joblib"
        ),
        "ML_RandomForest": joblib.load(
            model_dir / f"randomforest_{args.target}.joblib"
        ),
    }
    # Single-row online predictions are faster without parallel worker startup.
    for bundle in model_bundles.values():
        if hasattr(bundle["model"], "n_jobs"):
            bundle["model"].set_params(n_jobs=1)
    test_instances = recreate_test_instances(
        args.dataset, args.target, args.test_size, args.seed
    )

    rows = []
    for instance_id, problem in test_instances:
        for rule in jssp.RULES:
            result = jssp.schedule_dynamic_jobs(problem, rule)
            jssp.validate_dynamic_schedule(problem, result)
            rows.append({
                "instance_id": instance_id,
                "policy": rule,
                "makespan": result["makespan"],
                "mean_tardiness": result["mean_tardiness"],
                "total_tardiness": result["total_tardiness"],
                "tardy_percentage": result["tardy_percentage"],
                "mean_flow_time": result["mean_flow_time"],
                "rule_choices": "",
            })

        for policy_name, bundle in model_bundles.items():
            result, choices = run_ml_policy(problem, bundle)
            rows.append({
                "instance_id": instance_id,
                "policy": policy_name,
                "makespan": result["makespan"],
                "mean_tardiness": result["mean_tardiness"],
                "total_tardiness": result["total_tardiness"],
                "tardy_percentage": result["tardy_percentage"],
                "mean_flow_time": result["mean_flow_time"],
                "rule_choices": str(dict(choices)),
            })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Held-out independent instances: {len(test_instances)}")
    print("Mean complete-schedule metrics:")
    policies = sorted({row["policy"] for row in rows})
    for policy in policies:
        subset = [row for row in rows if row["policy"] == policy]
        print(
            f"{policy:<16} "
            f"makespan={statistics.mean(r['makespan'] for r in subset):.2f} | "
            f"mean tardiness={statistics.mean(r['mean_tardiness'] for r in subset):.2f} | "
            f"tardy%={statistics.mean(r['tardy_percentage'] for r in subset):.2f} | "
            f"flow={statistics.mean(r['mean_flow_time'] for r in subset):.2f}"
        )
    print(f"Results saved: {output.resolve()}")


if __name__ == "__main__":
    main()
