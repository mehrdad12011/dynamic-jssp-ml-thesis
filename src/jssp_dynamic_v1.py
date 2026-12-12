"""Dynamic Job Shop Scheduling simulator - Version 1.

Jobs arrive over time (release times). Each job has a fixed route through
machines, and each operation is non-preemptive. Dispatching decisions are
made whenever an operation can start on an idle machine.

This is an initial research implementation, not a final experimental model.
"""

import math
import random
import statistics
import time
from collections import defaultdict

RULES = ("FIFO", "SPT", "EDD", "CR", "SLACK")


def generate_dynamic_problem(
    num_jobs=20,
    num_machines=5,
    seed=None,
    interarrival_min=2,
    interarrival_max=6,
    processing_min=1,
    processing_max=10,
    due_date_factor=1.3,
):
    """Generate a reproducible dynamic JSSP instance.

    Each job visits every machine exactly once in a random order.
    The first job arrives at time 0; later release times are cumulative
    random interarrival times. Due date = release + factor * total work.
    """
    if num_jobs < 1 or num_machines < 1:
        raise ValueError("num_jobs and num_machines must be positive")
    if interarrival_min < 0 or interarrival_max < interarrival_min:
        raise ValueError("Invalid interarrival range")
    if processing_min <= 0 or processing_max < processing_min:
        raise ValueError("Invalid processing-time range")
    if due_date_factor <= 0:
        raise ValueError("due_date_factor must be positive")

    rng = random.Random(seed)
    jobs = {}
    release_times = {}
    due_dates = {}
    arrival = 0

    for j in range(num_jobs):
        if j > 0:
            arrival += rng.randint(interarrival_min, interarrival_max)
        name = f"J{j + 1}"
        route = list(range(num_machines))
        rng.shuffle(route)
        operations = [
            (f"M{machine + 1}", rng.randint(processing_min, processing_max))
            for machine in route
        ]
        jobs[name] = operations
        release_times[name] = arrival
        total_work = sum(duration for _machine, duration in operations)
        due_dates[name] = arrival + math.ceil(total_work * due_date_factor)

    return {
        "jobs": jobs,
        "release_times": release_times,
        "due_dates": due_dates,
    }


def schedule_dynamic_jobs(problem, rule="FIFO"):
    """Schedule a dynamic JSSP instance with one dispatching rule.

    A dispatching decision selects one eligible operation at a time. After
    each selection, the simulator rechecks the same timestamp, allowing
    independent operations to start simultaneously on different machines.
    """
    jobs = problem["jobs"]
    release_times = problem["release_times"]
    due_dates = problem["due_dates"]
    rule = rule.upper()

    if not jobs:
        raise ValueError("The problem must contain at least one job")
    if rule not in RULES:
        raise ValueError(f"Unknown rule: {rule}")
    if set(jobs) != set(release_times) or set(jobs) != set(due_dates):
        raise ValueError("Every job must have a release time and due date")

    for job, operations in jobs.items():
        if not operations:
            raise ValueError(f"{job} has no operations")
        if release_times[job] < 0 or due_dates[job] < 0:
            raise ValueError("Release times and due dates must be non-negative")
        for operation in operations:
            if len(operation) != 2:
                raise ValueError("Operations must be (machine, duration) pairs")
            machine, duration = operation
            if not isinstance(machine, str) or not machine:
                raise ValueError("Machine names must be non-empty strings")
            if duration <= 0:
                raise ValueError("Processing times must be positive")

    next_operation = {job: 0 for job in jobs}
    # For a not-yet-started job this is its release time. After an operation
    # is dispatched, it becomes that operation's completion time.
    job_ready = dict(release_times)
    machines = {
        machine
        for operations in jobs.values()
        for machine, _duration in operations
    }
    machine_free = {machine: 0 for machine in machines}

    total_operations = sum(len(ops) for ops in jobs.values())
    completed_operations = 0
    current_time = 0
    schedule = []
    decision_count = 0

    def remaining_work(job):
        idx = next_operation[job]
        return sum(duration for _machine, duration in jobs[job][idx:])

    def priority(candidate):
        job, op_index, machine, duration = candidate
        if rule == "FIFO":
            # Earliest time this job's next operation became ready.
            return (job_ready[job], release_times[job], job, op_index)
        if rule == "SPT":
            return (duration, job)
        if rule == "EDD":
            return (due_dates[job], job)

        remaining = remaining_work(job)
        slack = due_dates[job] - current_time - remaining
        if rule == "CR":
            return ((due_dates[job] - current_time) / remaining, job)
        return (slack, job)  # SLACK

    while completed_operations < total_operations:
        candidates = []
        for job, operations in jobs.items():
            idx = next_operation[job]
            if idx >= len(operations):
                continue
            machine, duration = operations[idx]
            if job_ready[job] <= current_time and machine_free[machine] <= current_time:
                candidates.append((job, idx, machine, duration))

        if not candidates:
            # The next possible event is either a job becoming available
            # (release/predecessor completion) or its required machine freeing.
            future_events = []
            for job, operations in jobs.items():
                idx = next_operation[job]
                if idx >= len(operations):
                    continue
                machine, _duration = operations[idx]
                earliest = max(job_ready[job], machine_free[machine])
                if earliest > current_time:
                    future_events.append(earliest)
            if not future_events:
                raise RuntimeError("No future event found; possible deadlock")
            current_time = min(future_events)
            continue

        selected = min(candidates, key=priority)
        job, op_index, machine, duration = selected
        start = current_time
        end = start + duration
        schedule.append({
            "job": job,
            "operation": op_index + 1,
            "machine": machine,
            "start": start,
            "end": end,
            "duration": duration,
            "release_time": release_times[job],
            "due_date": due_dates[job],
        })
        job_ready[job] = end
        machine_free[machine] = end
        next_operation[job] += 1
        completed_operations += 1
        decision_count += 1
        # Do not advance time here: another independent machine may also
        # be able to start an operation at this same timestamp.

    completion_times = {
        job: max(op["end"] for op in schedule if op["job"] == job)
        for job in jobs
    }
    tardiness = {
        job: max(0, completion_times[job] - due_dates[job])
        for job in jobs
    }
    flow_times = {
        job: completion_times[job] - release_times[job]
        for job in jobs
    }
    tardy_count = sum(value > 0 for value in tardiness.values())
    makespan = max(op["end"] for op in schedule)

    return {
        "rule": rule,
        "makespan": makespan,
        "operations": sorted(schedule, key=lambda x: (x["start"], x["machine"], x["job"])),
        "job_completion_times": completion_times,
        "job_tardiness": tardiness,
        "mean_tardiness": statistics.mean(tardiness.values()),
        "total_tardiness": sum(tardiness.values()),
        "tardy_jobs": tardy_count,
        "tardy_percentage": 100 * tardy_count / len(jobs),
        "mean_flow_time": statistics.mean(flow_times.values()),
        "total_flow_time": sum(flow_times.values()),
        "decision_count": decision_count,
    }


def validate_dynamic_schedule(problem, result):
    """Raise AssertionError if precedence, release, or machine constraints fail."""
    jobs = problem["jobs"]
    release_times = problem["release_times"]
    operations = result["operations"]
    expected = sum(len(ops) for ops in jobs.values())
    assert len(operations) == expected, "Missing or duplicate operations"

    by_job = defaultdict(list)
    by_machine = defaultdict(list)
    seen = set()
    for item in operations:
        job = item["job"]
        idx = item["operation"] - 1
        assert job in jobs, "Unknown job"
        assert 0 <= idx < len(jobs[job]), "Invalid operation number"
        assert (job, idx) not in seen, "Duplicate operation"
        seen.add((job, idx))
        expected_machine, expected_duration = jobs[job][idx]
        assert item["machine"] == expected_machine, "Wrong machine"
        assert item["duration"] == expected_duration, "Wrong duration"
        assert item["end"] - item["start"] == item["duration"], "Duration mismatch"
        assert item["start"] >= release_times[job], "Job started before arrival"
        by_job[job].append(item)
        by_machine[item["machine"]].append(item)

    for job, items in by_job.items():
        items.sort(key=lambda x: x["operation"])
        assert len(items) == len(jobs[job]), "Job has missing operations"
        for previous, current in zip(items, items[1:]):
            assert previous["end"] <= current["start"], "Job precedence violated"

    for machine, items in by_machine.items():
        items.sort(key=lambda x: x["start"])
        for previous, current in zip(items, items[1:]):
            assert previous["end"] <= current["start"], f"Machine overlap on {machine}"

    for job, items in by_job.items():
        assert max(x["end"] for x in items) == result["job_completion_times"][job]
    return True


def run_rule_comparison(problem):
    """Run all five rules on exactly the same dynamic instance."""
    results = {}
    for rule in RULES:
        result = schedule_dynamic_jobs(problem, rule)
        validate_dynamic_schedule(problem, result)
        results[rule] = result
    return results


def run_random_validation(num_instances=200, seed=1405):
    """Validate every rule on a reproducible collection of random instances."""
    rng = random.Random(seed)
    count = 0
    for _ in range(num_instances):
        instance_seed = rng.randint(0, 10**9)
        problem = generate_dynamic_problem(seed=instance_seed)
        for rule in RULES:
            result = schedule_dynamic_jobs(problem, rule)
            validate_dynamic_schedule(problem, result)
            count += 1
    return count


def summarize_results(results):
    """Compact comparison table as a list of dictionaries."""
    rows = []
    for rule in RULES:
        r = results[rule]
        rows.append({
            "rule": rule,
            "makespan": round(r["makespan"], 2),
            "mean_tardiness": round(r["mean_tardiness"], 2),
            "tardy_percentage": round(r["tardy_percentage"], 1),
            "mean_flow_time": round(r["mean_flow_time"], 2),
        })
    return rows


if __name__ == "__main__":
    print("Dynamic JSSP - Version 1")
    problem = generate_dynamic_problem(num_jobs=20, num_machines=5, seed=1405)
    print(f"Jobs: {len(problem['jobs'])}")
    print(f"Machines: {len({m for ops in problem['jobs'].values() for m, _ in ops})}")
    print(f"Arrival window: {min(problem['release_times'].values())} to {max(problem['release_times'].values())}")
    print("\nComparison on one common instance:")
    results = run_rule_comparison(problem)
    for row in summarize_results(results):
        print(row)
    print("\nRunning randomized validation...")
    checked = run_random_validation(num_instances=200, seed=1405)
    print(f"Validated schedules: {checked} (200 instances x 5 rules)")
