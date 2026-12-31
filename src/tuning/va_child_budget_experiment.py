import csv
import sys
import time
from os import makedirs, path

from core.lr_bnb import LR_BnB_Tree
from core.uflpp import UFLPP
from tuning.helper import (MULTIPLIER_SEEDS, TUNING_INSTANCES_DIRECTORY, RESULTS_DIRECTORY,
                           load_problems_from_folder)

TIME_LIMIT = 600.0
ROOT_MAX_ITERATIONS = 1000
# pure pseudocost branching
ETA_REL = 0
CHILD_LOCAL_SEARCH_ENABLED = True
CHILD_BUDGETS = [25, 50, 100, 200, 300]
SEED_NAMES = ["lp_duals", "min_c"]

LOG_DIRECTORY = path.join(RESULTS_DIRECTORY, "tuning", "va_child_budget")
OUTPUT_STEM = "raw_log_vcb"
COLUMNS = ["instance", "n_facilities", "n_customers", "seed", "child_max_iterations", "seconds",
           "nodes_popped", "nodes_evaluated", "solved", "objective_value", "final_lower_bound", "gap"]


def run_variant(problem: UFLPP, seed_type: int, child_max_iterations: int) -> dict:
    tree = LR_BnB_Tree(problem)
    start = time.perf_counter()
    solution = tree.solve(
        time_limit=TIME_LIMIT,
        root_max_iterations=ROOT_MAX_ITERATIONS,
        child_max_iterations=child_max_iterations,
        multiplier_initialization_type=seed_type,
        eta_rel=ETA_REL,
        verbose=False,
        child_local_search_enabled=CHILD_LOCAL_SEARCH_ENABLED
    )
    elapsed = time.perf_counter() - start
    return {"seconds": elapsed, "nodes_popped": tree.node_counts["n_popped"],
            "nodes_evaluated": tree.node_counts["n_evaluated"], "solved": tree.solved,
            "objective_value": solution.value, "final_lower_bound": tree.lower_bound}


def get_gap(result: dict) -> float:
    """returns the remaining optimality gap, 0 if the optimality of the incumbent was proven"""
    objective_value = result["objective_value"]
    if objective_value == 0.0 or objective_value == float("inf"):
        return float("nan")
    if result["solved"]:
        return 0.0
    return max(objective_value - result["final_lower_bound"], 0.0) / abs(objective_value)


def main() -> None:
    # expects exactly one argument, 0 selects lp_duals, 1 selects min_c
    if len(sys.argv) != 2 or sys.argv[1] not in ("0", "1"):
        print(f"Please specify exactly one argument out of (0, 1)!")
        sys.exit()
    seed_name = SEED_NAMES[int(sys.argv[1])]

    makedirs(LOG_DIRECTORY, exist_ok=True)
    stamp = time.strftime("%m_%d_%H_%M")
    output_path = path.join(LOG_DIRECTORY, f"{OUTPUT_STEM}_{seed_name}_{stamp}.csv")

    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)

        for problem in load_problems_from_folder(TUNING_INSTANCES_DIRECTORY):
            print(f"{problem.name} ({problem.n_facilities}x{problem.n_customers})")
            for child_budget in CHILD_BUDGETS:
                result = run_variant(problem, MULTIPLIER_SEEDS[seed_name], child_budget)
                gap = get_gap(result)
                writer.writerow([
                    problem.name, problem.n_facilities, problem.n_customers, seed_name,
                    child_budget, f"{result['seconds']:.3f}", result["nodes_popped"],
                    result["nodes_evaluated"], int(result["solved"]),
                    f"{result['objective_value']:.6f}", f"{result['final_lower_bound']:.6f}",
                    f"{gap:.8f}"
                ])
                file.flush()

                print(f"    finished with {seed_name} and an iteration budget of {child_budget}")


if __name__ == "__main__":
    main()
