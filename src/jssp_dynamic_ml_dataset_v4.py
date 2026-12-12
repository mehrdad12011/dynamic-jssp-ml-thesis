"""Generate a supervised-learning dataset for Dynamic JSSP.

Version 4 additionally records machine-specific workload and candidate-distribution features. Version 3 recorded best/second-best values, absolute/relative
margins, exact-tie counts, and the complete optimal-rule set for each objective.
The original deterministic best_rule_* labels are retained unchanged.



Requires jssp_dynamic_v1.py in the same directory.

Method:
1) Run each fixed dispatching rule to create diverse reachable states.
2) At sampled decision states, clone the exact simulator state.
3) Complete the remaining schedule five times, once per dispatching rule.
4) Store state features and the best continuation rule for several objectives.

The future release schedule is deliberately excluded from state features:
only jobs already released at the decision time contribute to features.
"""

import argparse
import copy
import csv
import math
import random
import statistics
import time
from pathlib import Path

import jssp_dynamic_v1 as jssp


ARRIVAL_SCENARIOS = ((1, 3), (2, 6), (4, 8))
DUE_DATE_FACTORS = (1.1, 1.3, 1.5, 1.8)
OBJECTIVES = (
    "mean_tardiness",
    "tardy_percentage",
    "makespan",
    "mean_flow_time",
)


def remaining_work(problem, next_operation, job):
    ops = problem["jobs"][job]
    idx = next_operation[job]
    return sum(duration for _machine, duration in ops[idx:])


def get_candidates(problem, state):
    candidates = []
    for job, ops in problem["jobs"].items():
        idx = state["next_operation"][job]
        if idx >= len(ops):
            continue
        machine, duration = ops[idx]
        if (
            problem["release_times"][job] <= state["current_time"]
            and state["job_ready"][job] <= state["current_time"]
            and state["machine_free"][machine] <= state["current_time"]
        ):
            candidates.append((job, idx, machine, duration))
    return candidates


def state_features(problem, state, candidates):
    """Calculate decision-time features without using future arrivals."""
    now = state["current_time"]
    jobs = problem["jobs"]
    released = [
        job for job in jobs
        if problem["release_times"][job] <= now
        and state["next_operation"][job] < len(jobs[job])
    ]
    all_released_count = sum(
        problem["release_times"][job] <= now for job in jobs
    )
    busy_machines = [
        machine for machine, free_at in state["machine_free"].items()
        if free_at > now
    ]
    machine_waiting = []
    for job in released:
        idx = state["next_operation"][job]
        machine, _duration = jobs[job][idx]
        if (
            state["job_ready"][job] <= now
            and state["machine_free"][machine] > now
        ):
            machine_waiting.append(job)

    rem = [remaining_work(problem, state["next_operation"], job)
           for job in released]
    slacks = [
        problem["due_dates"][job] - now
        - remaining_work(problem, state["next_operation"], job)
        for job in released
    ]
    urgencies = [problem["due_dates"][job] - now for job in released]
    ages = [now - problem["release_times"][job] for job in released]
    candidate_durations = [c[3] for c in candidates]
    candidate_slacks = [
        problem["due_dates"][job] - now
        - remaining_work(problem, state["next_operation"], job)
        for job, _idx, _machine, _duration in candidates
    ]
    candidate_cr = []
    for job, _idx, _machine, _duration in candidates:
        work = remaining_work(problem, state["next_operation"], job)
        candidate_cr.append(
            (problem["due_dates"][job] - now) / max(1, work)
        )

    def avg(values):
        return statistics.mean(values) if values else 0.0

    def minimum(values):
        return min(values) if values else 0.0

    def maximum(values):
        return max(values) if values else 0.0

    machine_busy_remaining = [
        free_at - now for free_at in state["machine_free"].values()
        if free_at > now
    ]

    # Additional decision-time features: machine-specific workload and
    # distributional summaries of currently eligible operations.
    machines = list(state["machine_free"].keys())
    remaining_machine_work = {machine: 0 for machine in machines}
    next_operation_machine_load = {machine: 0 for machine in machines}
    for job in released:
        idx = state["next_operation"][job]
        for machine, duration in jobs[job][idx:]:
            remaining_machine_work[machine] += duration
        next_machine = jobs[job][idx][0]
        next_operation_machine_load[next_machine] += 1

    candidate_machine_load = {machine: 0 for machine in machines}
    for _job, _idx, machine, _duration in candidates:
        candidate_machine_load[machine] += 1

    def std(values):
        return statistics.pstdev(values) if len(values) > 1 else 0.0

    def quantile(values, q):
        if not values:
            return 0.0
        ordered = sorted(values)
        pos = (len(ordered) - 1) * q
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return float(ordered[lo])
        return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))

    candidate_slack_std = std(candidate_slacks)
    candidate_cr_std = std(candidate_cr)
    candidate_duration_std = std(candidate_durations)
    machine_work_values = list(remaining_machine_work.values())
    next_load_values = list(next_operation_machine_load.values())
    candidate_load_values = list(candidate_machine_load.values())
    mean_machine_work = avg(machine_work_values)

    return {
        "current_time": now,
        "arrived_jobs": all_released_count,
        "unfinished_arrived_jobs": len(released),
        "completed_jobs": all_released_count - len(released),
        "remaining_operations_arrived": sum(
            len(jobs[job]) - state["next_operation"][job]
            for job in released
        ),
        "eligible_operations": len(candidates),
        "busy_machines": len(busy_machines),
        "idle_machines": len(state["machine_free"]) - len(busy_machines),
        "jobs_waiting_for_machine": len(machine_waiting),
        "avg_machine_busy_remaining": avg(machine_busy_remaining),
        "max_machine_busy_remaining": maximum(machine_busy_remaining),
        "avg_remaining_work": avg(rem),
        "min_remaining_work": minimum(rem),
        "max_remaining_work": maximum(rem),
        "avg_due_slack": avg(slacks),
        "min_due_slack": minimum(slacks),
        "max_due_slack": maximum(slacks),
        "overdue_unfinished_jobs": sum(value < 0 for value in slacks),
        "avg_due_urgency": avg(urgencies),
        "avg_job_age": avg(ages),
        "avg_eligible_processing_time": avg(candidate_durations),
        "min_eligible_processing_time": minimum(candidate_durations),
        "max_eligible_processing_time": maximum(candidate_durations),
        "avg_eligible_slack": avg(candidate_slacks),
        "min_eligible_slack": minimum(candidate_slacks),
        "avg_eligible_critical_ratio": avg(candidate_cr),
        "min_eligible_critical_ratio": minimum(candidate_cr),
        "std_machine_busy_remaining": std(machine_busy_remaining),
        "distinct_candidate_machines": sum(v > 0 for v in candidate_machine_load.values()),
        "candidate_machine_count_max": maximum(candidate_load_values),
        "candidate_machine_count_std": std(candidate_load_values),
        "candidate_processing_std": candidate_duration_std,
        "candidate_processing_median": statistics.median(candidate_durations) if candidate_durations else 0.0,
        "candidate_processing_q25": quantile(candidate_durations, 0.25),
        "candidate_processing_q75": quantile(candidate_durations, 0.75),
        "candidate_slack_std": candidate_slack_std,
        "candidate_slack_median": statistics.median(candidate_slacks) if candidate_slacks else 0.0,
        "candidate_slack_q25": quantile(candidate_slacks, 0.25),
        "candidate_slack_q75": quantile(candidate_slacks, 0.75),
        "candidate_critical_ratio_std": candidate_cr_std,
        "candidate_critical_ratio_median": statistics.median(candidate_cr) if candidate_cr else 0.0,
        "candidate_critical_ratio_q25": quantile(candidate_cr, 0.25),
        "candidate_critical_ratio_q75": quantile(candidate_cr, 0.75),
        "candidate_overdue_count": sum(v < 0 for v in candidate_slacks),
        "candidate_critical_count": sum(v < 1 for v in candidate_cr),
        "remaining_machine_work_max": maximum(machine_work_values),
        "remaining_machine_work_std": std(machine_work_values),
        "remaining_machine_work_cv": std(machine_work_values) / mean_machine_work if mean_machine_work else 0.0,
        "remaining_machine_work_max_to_mean": maximum(machine_work_values) / mean_machine_work if mean_machine_work else 0.0,
        "next_operation_machine_load_max": maximum(next_load_values),
        "next_operation_machine_load_std": std(next_load_values),
    }


def dispatch_priority(problem, state, candidate, rule):
    job, op_index, _machine, duration = candidate
    now = state["current_time"]
    due = problem["due_dates"][job]
    work = remaining_work(problem, state["next_operation"], job)

    if rule == "FIFO":
        return (
            state["job_ready"][job],
            problem["release_times"][job],
            job,
            op_index,
        )
    if rule == "SPT":
        return (duration, job)
    if rule == "EDD":
        return (due, job)
    if rule == "CR":
        return ((due - now) / max(1, work), job)
    if rule == "SLACK":
        return (due - now - work, job)
    raise ValueError(f"Unknown rule: {rule}")


def run_from_state(problem, initial_state, rule):
    """Roll out one fixed rule from a cloned state to schedule completion."""
    state = copy.deepcopy(initial_state)
    jobs = problem["jobs"]
    total_ops = sum(len(ops) for ops in jobs.values())

    while sum(state["next_operation"].values()) < total_ops:
        candidates = get_candidates(problem, state)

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
                raise RuntimeError("No future event found during rollout")
            state["current_time"] = min(future_events)
            continue

        selected = min(
            candidates,
            key=lambda c: dispatch_priority(problem, state, c, rule),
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
        job: max(
            op["end"] for op in state["schedule"] if op["job"] == job
        )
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
    return result


def collect_states_for_policy(problem, behavior_rule, sample_every=5):
    """Collect sampled reachable states from one behavior-rule trajectory."""
    jobs = problem["jobs"]
    state = {
        "current_time": 0,
        "next_operation": {job: 0 for job in jobs},
        "job_ready": dict(problem["release_times"]),
        "machine_free": {
            machine: 0
            for ops in jobs.values()
            for machine, _duration in ops
        },
        "schedule": [],
    }
    total_ops = sum(len(ops) for ops in jobs.values())
    snapshots = []
    decision_index = 0

    while sum(state["next_operation"].values()) < total_ops:
        candidates = get_candidates(problem, state)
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
                raise RuntimeError("No future event found in state collection")
            state["current_time"] = min(future_events)
            continue

        decision_index += 1
        if decision_index == 1 or decision_index % sample_every == 0:
            snapshots.append({
                "state": copy.deepcopy(state),
                "decision_index": decision_index,
                "features": state_features(problem, state, candidates),
            })

        selected = min(
            candidates,
            key=lambda c: dispatch_priority(
                problem, state, c, behavior_rule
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

    # Verify the behavior trajectory using the original simulator validator.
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
    return snapshots


def best_rule(results, metric):
    # Preserve the original deterministic label for backward compatibility.
    # Stable tie-breaking follows jssp.RULES order.
    return min(jssp.RULES, key=lambda rule: results[rule][metric])


def objective_diagnostics(results, metric, atol=1e-9):
    """Return tie/margin metadata without changing the original target label.

    The second-best value is the second order statistic (ties included).
    Exact ties use absolute tolerance only; near-ties remain distinct.
    """
    ordered = sorted(
        ((float(results[rule][metric]), rule) for rule in jssp.RULES),
        key=lambda item: (item[0], jssp.RULES.index(item[1])),
    )
    best_value = ordered[0][0]
    second_value = ordered[1][0]
    optimal_rules = [
        rule for value, rule in ordered
        if abs(value - best_value) <= atol
    ]
    margin = max(0.0, second_value - best_value)
    relative_margin = margin / max(abs(second_value), 1e-12)
    return {
        f"{metric}_best_value": best_value,
        f"{metric}_second_best_value": second_value,
        f"{metric}_margin": margin,
        f"{metric}_relative_margin": relative_margin,
        f"{metric}_tie_count": len(optimal_rules),
        f"{metric}_optimal_rules": "|".join(
            rule for rule in jssp.RULES if rule in optimal_rules
        ),
    }


def make_dataset(
    instances_per_setting=3,
    sample_every=5,
    base_seed=1405,
    num_jobs=20,
    num_machines=5,
):
    # Allocate a fresh, unique seed to every parameter-setting/replicate
    # combination. Reusing one seed across due-date or arrival settings
    # creates related instance families that can leak across data splits.
    seed_rng = random.Random(base_seed)
    used_seeds = set()

    def next_unique_seed():
        while True:
            candidate = seed_rng.randint(0, 2**31 - 1)
            if candidate not in used_seeds:
                used_seeds.add(candidate)
                return candidate

    rows = []
    state_id = 0
    rollouts = 0
    start_time = time.perf_counter()

    total_instances = (
        len(ARRIVAL_SCENARIOS) * len(DUE_DATE_FACTORS)
        * instances_per_setting
    )
    instance_number = 0

    for arrival_min, arrival_max in ARRIVAL_SCENARIOS:
        for due_factor in DUE_DATE_FACTORS:
            for replicate in range(1, instances_per_setting + 1):
                seed = next_unique_seed()
                instance_number += 1
                problem = jssp.generate_dynamic_problem(
                    num_jobs=num_jobs,
                    num_machines=num_machines,
                    seed=seed,
                    interarrival_min=arrival_min,
                    interarrival_max=arrival_max,
                    due_date_factor=due_factor,
                )
                instance_id = (
                    f"A{arrival_min}-{arrival_max}_D{due_factor:.2f}"
                    f"_R{replicate:04d}_S{seed}"
                )

                # Collect states from all five behavior policies to avoid
                # training only on the trajectory of a single rule.
                for behavior_rule in jssp.RULES:
                    snapshots = collect_states_for_policy(
                        problem, behavior_rule, sample_every
                    )
                    for snapshot in snapshots:
                        results = {}
                        for evaluation_rule in jssp.RULES:
                            results[evaluation_rule] = run_from_state(
                                problem, snapshot["state"], evaluation_rule
                            )
                            rollouts += 1

                        labels = {
                            metric: best_rule(results, metric)
                            for metric in OBJECTIVES
                        }
                        state_id += 1
                        row = {
                            "state_id": state_id,
                            "instance_id": instance_id,
                            "replicate": replicate,
                            "instance_seed": seed,
                            "arrival_min": arrival_min,
                            "arrival_max": arrival_max,
                            "due_date_factor": due_factor,
                            "num_jobs": num_jobs,
                            "num_machines": num_machines,
                            "behavior_rule": behavior_rule,
                            "decision_index": snapshot["decision_index"],
                        }
                        row.update(snapshot["features"])
                        for metric, label in labels.items():
                            row[f"best_rule_{metric}"] = label
                            row.update(objective_diagnostics(results, metric))
                        # Keep all counterfactual outcomes for auditability.
                        for rule in jssp.RULES:
                            for metric in OBJECTIVES:
                                row[f"{rule}_{metric}"] = results[rule][metric]
                        rows.append(row)

                print(
                    f"Instances: {instance_number}/{total_instances} | "
                    f"labeled states: {state_id} | rollouts: {rollouts}"
                )

    elapsed = time.perf_counter() - start_time
    return rows, rollouts, elapsed


def write_csv(path, rows):
    if not rows:
        raise ValueError("Dataset is empty")
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Generate counterfactual supervised-learning data for JSSP (feature set v4)."
    )
    parser.add_argument("--instances", type=int, default=3,
                        help="Instances per arrival/due-date setting.")
    parser.add_argument("--sample-every", type=int, default=5,
                        help="Keep every Nth dispatch decision (plus first).")
    parser.add_argument("--jobs", type=int, default=20)
    parser.add_argument("--machines", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1405)
    parser.add_argument("--output", default="dynamic_jssp_ml_dataset_v2.csv")
    args = parser.parse_args()

    if min(args.instances, args.sample_every, args.jobs, args.machines) < 1:
        parser.error("All numeric arguments must be positive")

    rows, rollouts, elapsed = make_dataset(
        instances_per_setting=args.instances,
        sample_every=args.sample_every,
        base_seed=args.seed,
        num_jobs=args.jobs,
        num_machines=args.machines,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)

    print("\nDataset generation completed.")
    print(f"Labeled decision states: {len(rows)}")
    print(f"Counterfactual rollouts: {rollouts}")
    print(f"Elapsed seconds: {elapsed:.2f}")
    print(f"Dataset saved to: {output.resolve()}")
    print("\nLabel distribution (mean tardiness):")
    counts = {rule: 0 for rule in jssp.RULES}
    for row in rows:
        counts[row["best_rule_mean_tardiness"]] += 1
    for rule, count in counts.items():
        print(f"  {rule}: {count}")


if __name__ == "__main__":
    main()
