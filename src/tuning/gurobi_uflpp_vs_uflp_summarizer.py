import csv
import glob
import json
import math
from os import path

from core.mip_solver import ProblemType
from tuning.gurobi_uflpp_vs_uflp_experiment import INSTANCE_SIZES, LOG_DIRECTORY, TIME_LIMIT

# the json written by core.mip_solver.BoundLogger, None if the run left no log (e.g. after OOM kill)
Log = dict | None
# Logs[problem_type][size] = Log
Logs = dict[ProblemType, dict[int, Log]]
# result of one (instance, problem_type) pair:
#     runtime in seconds if solved to optimality
#     gap in percent if not solved but upper and lower bound are both finite
#     None if the run left no log or no gap can be computed
Result = tuple[str, float | None]
PROBLEM_TYPES = [ProblemType.UFLPP, ProblemType.UFLP]

def get_latest_log_path(size: int, problem_type: ProblemType) -> str | None:
    matches = glob.glob(path.join(LOG_DIRECTORY, f"u{size}x{size}_0_{problem_type.name}_*.json"))
    # returns None if the run produced no log (e.g. after OOM kill)
    if not matches:
        return None
    return max(matches, key=path.getmtime)


def summarize_run(log: Log) -> Result:
    if log is None:
        return "none", None
    summary = log["summary"]
    if summary["solved"]:
        return "runtime", summary["runtime"]
    objective, bound = summary["objective"], summary["bound"]
    if objective is None or bound is None:
        return "none", None
    if not math.isfinite(objective) or not math.isfinite(bound) or objective == 0.0:
        return "none", None
    return "gap", 100.0 * abs(objective - bound) / abs(objective)


def get_gap(objective: float | None, bound: float | None) -> float:
    """primal-dual gap 1 while there is no solution or no finite bound or if solution
    and bound differ in sign
    """
    if objective is None or bound is None or not math.isfinite(objective) \
            or not math.isfinite(bound) or objective * bound < 0.0:
        return 1.0
    if objective == 0.0 and bound == 0.0:
        return 0.0
    return abs(objective - bound) / max(abs(objective), abs(bound))


def compute_primal_dual_integral(log: Log) -> float:
    if log is None:
        return TIME_LIMIT
    summary = log["summary"]
    end = min(summary["runtime"], TIME_LIMIT) if summary["solved"] else TIME_LIMIT

    # every bound change as (time, kind, value), the final summary is the last change
    changes = [(entry["time"], "objective", entry["value"]) for entry in log["upper_bounds"]]
    changes += [(entry["time"], "bound", entry["value"]) for entry in log["lower_bounds"]]
    for kind in ["objective", "bound"]:
        if summary[kind] is not None:
            changes.append((summary["runtime"], kind, summary[kind]))
    changes.sort(key=lambda change: change[0])

    integral, last_time = 0.0, 0.0
    objective, bound = None, None
    for change_time, kind, value in changes:
        change_time = min(change_time, end)
        integral += get_gap(objective, bound) * (change_time - last_time)
        last_time = change_time
        if kind == "objective":
            objective = value if objective is None else min(objective, value)
        else:
            bound = value if bound is None else max(bound, value)
    return integral + get_gap(objective, bound) * (end - last_time)


def read_logs() -> Logs:
    logs = {problem_type: {} for problem_type in PROBLEM_TYPES}
    for problem_type in PROBLEM_TYPES:
        for size in INSTANCE_SIZES:
            log_path = get_latest_log_path(size, problem_type)
            if log_path is None:
                logs[problem_type][size] = None
                continue
            with open(log_path) as file:
                logs[problem_type][size] = json.load(file)
    return logs


def write_results(file_path: str, logs: Logs) -> None:
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["problem_type", "size", "kind", "value"])
        for problem_type in PROBLEM_TYPES:
            for size in INSTANCE_SIZES:
                kind, value = summarize_run(logs[problem_type][size])
                writer.writerow([problem_type.name, size, kind,
                                 "" if value is None else f"{value:.4f}"])


def write_integrals(file_path: str, logs: Logs) -> None:
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["problem_type", "size", "integral"])
        for problem_type in PROBLEM_TYPES:
            for size in INSTANCE_SIZES:
                integral = compute_primal_dual_integral(logs[problem_type][size])
                writer.writerow([problem_type.name, size, f"{integral:.4f}"])


def write_integral_distribution(file_path: str, logs: Logs, problem_type: ProblemType) -> None:
    """writes the share of instances with a primal-dual integral of at most x, as steps for
    pgfplots' const plot, from (0, 0) to (TIME_LIMIT, 100)
        integral   primal-dual integral in seconds
        share      percentage of instances whose integral is at most integral
    """
    integrals = sorted(compute_primal_dual_integral(logs[problem_type][size])
                       for size in INSTANCE_SIZES)
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["integral", "share"])
        writer.writerow([f"{0.0:.4f}", f"{0.0:.4f}"])
        for count, integral in enumerate(integrals, start=1):
            writer.writerow([f"{integral:.4f}", f"{100.0 * count / len(integrals):.4f}"])
        writer.writerow([f"{TIME_LIMIT:.4f}", f"{100.0:.4f}"])


def main() -> None:
    logs = read_logs()
    write_results(path.join(LOG_DIRECTORY, "runtime_or_gap_by_size.csv"), logs)
    write_integrals(path.join(LOG_DIRECTORY, "primal_dual_integral_by_size.csv"), logs)
    for problem_type in PROBLEM_TYPES:
        write_integral_distribution(
            path.join(LOG_DIRECTORY, f"primal_dual_integral_distribution_{problem_type.name}.csv"),
            logs, problem_type
        )
    print("Success!")

if __name__ == "__main__":
    main()
