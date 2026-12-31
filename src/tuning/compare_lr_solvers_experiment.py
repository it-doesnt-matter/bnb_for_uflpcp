import csv
from os import makedirs, path
import time
from collections.abc import Callable
from functools import partial
from typing import Any

import gurobipy as gp
import numpy as np

from core.combinatorial_LR import (
    solve_LR_with_subgradient_optimization,
    solve_LR_with_volume_algorithm
)
from core.fixations import Fixations
from core.heuristics import greedy_construction, variable_neighborhood_search
from core.lr_bnb import get_initial_multipliers
from core.mip_solver import solve_LP_relaxation
from core.uflpp import UFLPP
from tuning.helper import (LP_SIZES, MULTIPLIER_SEEDS, TUNING_INSTANCES_DIRECTORY,
                           RESULTS_DIRECTORY, load_problems_from_folder)


VNS_SEED = 0
VNS_MAX_NO_IMPROVE = 300
MAX_ITERATIONS = 1500
SO_NOOPS = 30
VA_NOOPS = 20
STEP_VALUES = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]

LOG_DIRECTORY = path.join(RESULTS_DIRECTORY, "tuning", "compare_lr_solvers")
OUTPUT_STEM = "raw_log_cls"
CSV_COLUMNS = ["instance", "method", "seed", "setting", "k", "elapsed",
               "lr_incumbent", "lr_current", "lp_bound", "upper_bound", "seed_seconds"]


# a variant is one configuration under test (SO or VA, a multiplier seed, a setting)
# it gets an instance and its upper bound and returns the per-iteration history
# and the seconds it took to compute the initial multipliers, which elapsed does not include
Variant = Callable[[UFLPP, float], tuple[list[dict], float]]


def start_gurobi_environment() -> float:
    """starts the default Gurobi environment and returns how long that took
    the environment is started only once per process, so it is not part of any seed_seconds
    """
    start = time.perf_counter()
    gp.Model().dispose()
    return time.perf_counter() - start


def get_timed_initial_multipliers(
    problem: UFLPP,
    multiplier_initialization_type: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """returns la, mu from get_initial_multipliers and the seconds that call took"""
    start = time.perf_counter()
    la, mu = get_initial_multipliers(problem, multiplier_initialization_type)
    return la, mu, time.perf_counter() - start


def get_initial_incumbent_value(problem: UFLPP) -> float:
    """returns the value of the initial incumbent that BnB_Tree.solve() computes for problem"""
    vns_result = variable_neighborhood_search(
        problem, greedy_construction(problem), seed=VNS_SEED,
        max_no_improve=VNS_MAX_NO_IMPROVE, use_swap_shake=False
    )
    return vns_result.solution.value


def run_subgradient_optimization(
    problem: UFLPP,
    upper_bound: float,
    max_iterations: int,
    multiplier_initialization_type: int,
    beta: float
) -> tuple[list, float]:
    history: list = []
    fixations = Fixations.none_fixed(problem.n_facilities)
    la, mu, seed_seconds = get_timed_initial_multipliers(problem, multiplier_initialization_type)
    solve_LR_with_subgradient_optimization(
        problem, upper_bound, fixations, la, mu, max_iterations=max_iterations,
        max_no_improve=SO_NOOPS, beta=beta, beta_min=0.0,
        stop_at_upper_bound=False, history=history
    )
    return history, seed_seconds


def run_volume_algorithm(
    problem: UFLPP,
    upper_bound: float,
    max_iterations: int,
    multiplier_initialization_type: int,
    f: float
) -> tuple[list, float]:
    history: list = []
    fixations = Fixations.none_fixed(problem.n_facilities)
    la, mu, seed_seconds = get_timed_initial_multipliers(problem, multiplier_initialization_type)
    solve_LR_with_volume_algorithm(
        problem, upper_bound, fixations, la, mu, max_iterations, VA_NOOPS,
        f_init=f,
        stop_at_upper_bound=False, history=history
    )
    return history, seed_seconds


def write_run_results(
    prefix: list,
    writer: Any,
    lp_bound: float | None,
    upper_bound: float,
    history: list[dict],
    seed_seconds: float
) -> None:
    lp_text = "" if lp_bound is None else f"{lp_bound:.6f}"
    for entry in history:
        writer.writerow([
            *prefix, entry["k"], f"{entry['elapsed']:.6f}", f"{entry['incumbent']:.6f}",
            f"{entry['current']:.6f}", lp_text, f"{upper_bound:.6f}", f"{seed_seconds:.6f}"
        ])


def run_experiment(
    output_path: str,
    variants: list[tuple[str, str, float, Variant]],
) -> None:
    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)

        for problem in load_problems_from_folder(TUNING_INSTANCES_DIRECTORY):
            if (problem.n_facilities, problem.n_customers) in LP_SIZES:
                lp_value = solve_LP_relaxation(problem).value
                print(f"computed LP relaxation for {problem.name}")
            else:
                lp_value = None
                print(f"skipped LP relaxation for {problem.name}")
            upper_bound = get_initial_incumbent_value(problem)
            print(f"computed the initial incumbent of {problem.name} with value {upper_bound:.6f}")

            for method_label, seed_name, setting, run_variant in variants:
                history, seed_seconds = run_variant(problem, upper_bound)
                write_run_results(
                    [problem.name, method_label, seed_name, f"{setting:g}"],
                    writer, lp_value, upper_bound, history, seed_seconds
                )
                print(f"    finished {method_label} with {seed_name} at setting {setting:g}")

            file.flush()


def main() -> None:
    makedirs(LOG_DIRECTORY, exist_ok=True)
    stamp = time.strftime("%m_%d_%H_%M")
    file_path = path.join(LOG_DIRECTORY, f"{OUTPUT_STEM}_{stamp}.csv")
    variants = []
    for seed_name, seed_type in MULTIPLIER_SEEDS.items():
        for beta in STEP_VALUES:
            run_variant = partial(run_subgradient_optimization, max_iterations=MAX_ITERATIONS,
                                  multiplier_initialization_type=seed_type, beta=beta)
            variants.append(("SO", seed_name, beta, run_variant))
        for f in STEP_VALUES:
            run_variant = partial(run_volume_algorithm, max_iterations=MAX_ITERATIONS,
                                  multiplier_initialization_type=seed_type, f=f)
            variants.append(("VA", seed_name, f, run_variant))
    print(f"started the Gurobi environment in {start_gurobi_environment():.3f} s")
    run_experiment(file_path, variants)


if __name__ == "__main__":
    main()
