import csv
import time
from datetime import datetime
from os import makedirs, path
from typing import Callable, TypeVar

import numpy as np
from gurobipy import GRB

from core.heuristics import (
    VNSResult,
    greedy_construction,
    local_search,
    stingy_construction,
    variable_neighborhood_search
)
from core.mip_solver import ProblemType, build_model, read_solution
from core.uflpp import UFLPP
from tuning.helper import (LP_SIZES, TUNING_INSTANCES_DIRECTORY, RESULTS_DIRECTORY,
                           load_problems_from_folder)

LOG_DIRECTORY = path.join(RESULTS_DIRECTORY, "tuning", "root_ub_heuristics")
OUTPUT_STEM = "raw_log_rubh"
CSV_COLUMNS = ["method", "best", "mean", "worst", "time", "runs", "shakes", "values", "instance",
               "n_facilities", "n_customers", "reference", "reference_time", "reference_proven",
               "gap_best", "gap_mean", "gap_worst"]
# separates the solution values of the seeds in the values column
VALUE_SEPARATOR = ";"

# the vns does 5 runs with those different seeds, as it is non-deterministic
SEEDS = [0, 1, 2, 3, 4]
# consecutive non-improving shakes until the vns stops
VNS_BUDGETS = [50, 100, 150, 300]
REFERENCE_TIME_LIMIT = 600.0
TOLERANCE = 1e-6
# whatever the timed call returns
T = TypeVar("T")


def timed_call(call: Callable[[], T]) -> tuple[T, float]:
    start = time.perf_counter()
    result = call()
    return result, time.perf_counter() - start


def compute_reference(problem: UFLPP) -> tuple[float, float, bool]:
    """computes a reference solution with Gurobi and REFERENCE_TIME_LIMIT
    only applied for instances with a size in LP_SIZES
    """
    if (problem.n_facilities, problem.n_customers) not in LP_SIZES:
        return float("nan"), float("nan"), False
    start = time.perf_counter()
    model, x, y = build_model(
        problem, ProblemType.UFLPP, None,
        np.asarray(problem.open_costs, dtype=np.float64),
        np.asarray(problem.serve_costs, dtype=np.float64),
        REFERENCE_TIME_LIMIT
    )
    model.setParam("TimeLimit", max(0.0, REFERENCE_TIME_LIMIT - (time.perf_counter() - start)))
    model.optimize()
    runtime = time.perf_counter() - start
    solution = read_solution(model, x, y)
    proven = model.Status == GRB.OPTIMAL
    model.dispose()
    return solution.value, runtime, proven


def get_relative_gap(value: float, reference: float) -> float:
    """percentage by which value exceeds reference
    can be negative if the reference is an unproven incumbent
    nan when either side is infinite or reference is 0
    anything within TOLERANCE of reference is reported as exactly 0
    """
    if not np.isfinite(reference) or reference == 0.0 or not np.isfinite(value):
        return float("nan")
    gap = (value - reference) / abs(reference)
    return 0.0 if abs(gap) < TOLERANCE else 100.0 * gap


def get_method_summary(method: str, values: list[float], total_time: float, shakes: float) -> list:
    return [method, min(values), float(np.mean(values)), max(values),
            total_time, len(values), shakes, VALUE_SEPARATOR.join(str(value) for value in values)]


def get_vns_summary(
    method: str, results: list[tuple[VNSResult, float]], start_time: float = 0.0
) -> list:
    """summarizes a vns run over all its seeds"""
    runs = [run for run, _ in results]
    times = [start_time + elapsed for _, elapsed in results]
    return get_method_summary(method, [run.solution.value for run in runs], float(np.mean(times)),
                              float(np.mean([run.shakes for run in runs])))


def run_stages(problem: UFLPP, name: str) -> list[list]:
    """stage 1 is construction only, stage 2 also includes local search, stage 3 adds vns"""
    if name == "greedy":
        start, construction_time = timed_call(lambda: greedy_construction(problem))
    else:
        start, construction_time = timed_call(lambda: stingy_construction(problem))
    construction_value = problem.convert_to_solution(start).value

    ls_solution, ls_time = timed_call(lambda: local_search(problem, start))

    rows = [
        get_method_summary(name, [construction_value], construction_time, 0.0),
        get_method_summary(f"{name}_ls", [ls_solution.value], construction_time + ls_time, 0.0)
    ]
    for budget in VNS_BUDGETS:
        vns_results = [
            timed_call(lambda: variable_neighborhood_search(problem, start, seed=seed,
                                                            max_no_improve=budget))
            for seed in SEEDS
        ]
        rows.append(get_vns_summary(f"{name}_vns_{budget}", vns_results, construction_time))
    return rows


def benchmark(problem: UFLPP) -> list[list]:
    rows = (run_stages(problem, "greedy") + run_stages(problem, "stingy"))

    reference, reference_time, proven = compute_reference(problem)
    for row in rows:
        best, mean, worst = row[1], row[2], row[3]
        row.extend([problem.name, problem.n_facilities, problem.n_customers,
                    reference, reference_time, proven,
                    get_relative_gap(best, reference),
                    get_relative_gap(mean, reference),
                    get_relative_gap(worst, reference)])
    return rows


def main() -> None:
    makedirs(LOG_DIRECTORY, exist_ok=True)
    stamp = datetime.now().strftime("%m_%d_%H_%M")
    output_file = path.join(LOG_DIRECTORY, f"{OUTPUT_STEM}_{stamp}.csv")

    problems = load_problems_from_folder(TUNING_INSTANCES_DIRECTORY)
    with open(output_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)
        for problem in problems:
            print(f"started with {problem.name}")
            rows = benchmark(problem)
            writer.writerows(rows)
            file.flush()


if __name__ == "__main__":
    main()
