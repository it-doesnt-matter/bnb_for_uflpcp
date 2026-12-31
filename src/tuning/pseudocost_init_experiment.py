import csv
import sys
import time
from os import makedirs, path
from typing import NamedTuple

from core.lr_bnb import LR_BnB_Node, LR_BnB_Tree
from core.uflpp import UFLPP
from tuning.helper import (MULTIPLIER_SEEDS, TUNING_INSTANCES_DIRECTORY, RESULTS_DIRECTORY,
                           load_problems_from_folder)

TIME_LIMIT = 600.0
# lr_bnb solve parameters
ROOT_MAX_ITERATIONS = 1000
CHILD_MAX_ITERATIONS = 200
MULTIPLIER_SEED = MULTIPLIER_SEEDS["min_c"]
# every child node runs the local search
CHILD_LOCAL_SEARCH_ENABLED = True

LOG_DIRECTORY = path.join(RESULTS_DIRECTORY, "tuning", "pseudo_init")
OUTPUT_STEM = "raw_log_pi"
# the instances are split into two parts that can run as separate jobs
PART_SUFFIXES = ["_0", "_1"]
COLUMNS = ["variant", "instance", "n_facilities", "n_customers", "seconds", "solved",
           "nodes_popped", "nodes_evaluated", "nodes_pruned", "objective_value",
           "final_lower_bound", "gap", "probes", "branching_seconds"]


class Variant(NamedTuple):
    name: str
    eta_rel: int


VARIANTS = [
    # pure pseudocost branching
    Variant("pseudocost", 0),
    # pseudocost branching with strong branching initialization
    Variant("init", 1)
]


class Timed_Branching_LR_BnB_Tree(LR_BnB_Tree):
    """lr_bnb that measures the time spent choosing branching facilities, probing included"""

    def __init__(self, problem: UFLPP) -> None:
        super().__init__(problem)
        self.branching_seconds = 0.0

    def set_branching_facility(self, node: LR_BnB_Node) -> None:
        start = time.perf_counter()
        super().set_branching_facility(node)
        self.branching_seconds += time.perf_counter() - start


def run_variant(problem: UFLPP, variant: Variant, log_path: str) -> dict:
    tree = Timed_Branching_LR_BnB_Tree(problem)
    start = time.perf_counter()
    solution = tree.solve(
        time_limit=TIME_LIMIT,
        root_max_iterations=ROOT_MAX_ITERATIONS,
        child_max_iterations=CHILD_MAX_ITERATIONS,
        multiplier_initialization_type=MULTIPLIER_SEED,
        eta_rel=variant.eta_rel,
        verbose=False,
        log_path=log_path,
        child_local_search_enabled=CHILD_LOCAL_SEARCH_ENABLED
    )
    elapsed = time.perf_counter() - start
    return {"seconds": elapsed, "solved": tree.solved, "nodes_popped": tree.node_counts["n_popped"],
            "nodes_evaluated": tree.node_counts["n_evaluated"],
            "nodes_pruned": tree.node_counts["n_pruned"], "objective_value": solution.value,
            "final_lower_bound": tree.lower_bound, "probes": tree.n_probes,
            "branching_seconds": tree.branching_seconds}


def get_gap(result: dict) -> float:
    """returns the remaining optimality gap, 0 if the optimality of the incumbent was proven"""
    objective_value = result["objective_value"]
    if objective_value == 0.0 or objective_value == float("inf"):
        return float("nan")
    if result["solved"]:
        return 0.0
    return max(objective_value - result["final_lower_bound"], 0.0) / abs(objective_value)


def main() -> None:
    # expects exactly one argument, 0 selects the instances ending in _0, 1 the ones ending in _1
    if len(sys.argv) != 2 or sys.argv[1] not in ("0", "1"):
        print(f"Please specify exactly one argument out of (0, 1)!")
        sys.exit()
    part = int(sys.argv[1])

    makedirs(path.join(LOG_DIRECTORY, "json"), exist_ok=True)
    stamp = time.strftime("%m_%d_%H_%M")
    output_path = path.join(LOG_DIRECTORY, f"{OUTPUT_STEM}_part{part}_{stamp}.csv")

    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)

        for problem in load_problems_from_folder(TUNING_INSTANCES_DIRECTORY):
            if not problem.name.endswith(PART_SUFFIXES[part]):
                continue
            print(f"{problem.name} ({problem.n_facilities}x{problem.n_customers})")
            for variant in VARIANTS:
                log_path = path.join(LOG_DIRECTORY, "json",
                                     f"{OUTPUT_STEM}_{problem.name}_{variant.name}_{stamp}.json")
                result = run_variant(problem, variant, log_path)
                writer.writerow([
                    variant.name, problem.name, problem.n_facilities, problem.n_customers,
                    f"{result['seconds']:.3f}", int(result["solved"]), result["nodes_popped"],
                    result["nodes_evaluated"], result["nodes_pruned"],
                    f"{result['objective_value']:.6f}", f"{result['final_lower_bound']:.6f}",
                    f"{get_gap(result):.8f}", result["probes"], f"{result['branching_seconds']:.3f}"
                ])
                file.flush()

                print(f"    finished {variant.name}")


if __name__ == "__main__":
    main()
