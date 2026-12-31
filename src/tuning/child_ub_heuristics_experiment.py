import csv
import sys
import time
from os import makedirs, path
from typing import NamedTuple

from core.bnb import BnB_Node, BnB_Tree
from core.heuristics import prepare_starting_point, variable_neighborhood_search
from core.lr_bnb import LR_BnB_Tree
from core.dd_bnb import DD_BnB_Tree
from core.timed_logger import Logger
from core.uflpp import UFLPP, Solution
from tuning.helper import (MULTIPLIER_SEEDS, TUNING_INSTANCES_DIRECTORY, RESULTS_DIRECTORY,
                           load_problems_from_folder)

TIME_LIMIT = 600.0
# lr_bnb solve parameters
ROOT_MAX_ITERATIONS = 1000
CHILD_MAX_ITERATIONS = 200
MULTIPLIER_SEED = MULTIPLIER_SEEDS["min_c"]
# pure pseudocost branching
ETA_REL = 0
# dd_bnb constructor parameters
DD_WARM_START = True

LOG_DIRECTORY = path.join(RESULTS_DIRECTORY, "tuning", "child_ub_heuristics")
OUTPUT_STEM = "raw_log_cuh"
COLUMNS = ["solver", "variant", "instance", "n_facilities", "n_customers", "seconds",
           "solved", "nodes_popped", "nodes_evaluated", "nodes_pruned", "objective_value",
           "final_lower_bound", "gap", "root_upper_bound", "seconds_to_final_incumbent",
           "ub_improvements", "heuristic_calls", "heuristic_seconds", "heuristic_share"]


class Variant(NamedTuple):
    name: str
    # "none", "repair", "descend" or "vns"
    heuristic: str
    # consecutive non-improving shakes until stopped, only used by "vns"
    max_shakes: int = 0


VARIANTS = [
    # runs no ub heuristic at all
    Variant("none", "none"),
    Variant("repair", "repair"),
    Variant("descend", "descend"),
    Variant("vns_5", "vns", 5),
    Variant("vns_20", "vns", 20)
]


class ChildHeuristicMixin(BnB_Tree):
    """allows us to test the different heuristics"""

    def __init__(self, problem: UFLPP, variant: Variant, **tree_kwargs) -> None:
        super().__init__(problem, **tree_kwargs)
        self.variant = variant
        self.heuristic_calls = 0
        self.heuristic_seconds = 0.0
        # doesn't count improvements from feasible relaxations or fully fixed nodes
        self.ub_improvements = 0
        self.solve_start = None
        self.root_upper_bound = None
        self.seconds_to_final_incumbent = None

    def solve(self, **kwargs) -> Solution:
        self.solve_start = time.perf_counter()
        solution = super().solve(**kwargs)
        # a tree that ends at the root never reaches update_bounds_and_prune
        if self.root_upper_bound is None:
            self.root_upper_bound = self.incumbent.value
            self.seconds_to_final_incumbent = 0.0
        return solution

    def derive_child_feasible_solution(self, node: BnB_Node) -> None:
        start = time.perf_counter()
        if node.feasible_solution is None:
            value_before = float("inf")
        # only enters here if the relaxation returned a feasible solution
        else:
            value_before = node.feasible_solution.value

        is_fully_fixed = not node.fixations.is_free.any()
        # a fully fixed node is evaluated directly by every variant, no heuristic is needed
        if is_fully_fixed or self.variant.heuristic == "descend":
            node.derive_feasible_solution()
        elif self.variant.heuristic == "repair":
            self.derive_by_repair(node)
        elif self.variant.heuristic == "vns":
            self.derive_by_vns(node)
        elif node.feasible_solution is None:
            # this is needed for "none"
            # update_bounds_and_prune expects a solution on every child
            node.feasible_solution = Solution([], [], float("inf"))

        is_new_incumbent = node.feasible_solution.value < min(value_before, self.incumbent.value)
        # doesn't count improvements from fully fixed nodes or feasible relaxations
        if not is_fully_fixed and is_new_incumbent:
            self.ub_improvements += 1
        self.heuristic_calls += 1
        self.heuristic_seconds += time.perf_counter() - start

    def derive_by_repair(self, node: BnB_Node) -> None:
        seed = node.get_local_search_seed()
        is_open = prepare_starting_point(self.problem, seed, node.fixations.is_open,
                                         node.fixations.is_closed)
        solution = self.problem.convert_to_solution(is_open)
        if node.feasible_solution is None or solution.value < node.feasible_solution.value:
            node.feasible_solution = solution

    def derive_by_vns(self, node: BnB_Node) -> None:
        starting_point = node.get_local_search_seed()
        # the evaluation index gives every node its own reproducible shake sequence
        result = variable_neighborhood_search(self.problem, starting_point, node.fixations,
                                              seed=self.node_counts["n_evaluated"],
                                              max_no_improve=self.variant.max_shakes)
        if node.feasible_solution is None or result.solution.value < node.feasible_solution.value:
            node.feasible_solution = result.solution

    def update_bounds_and_prune(self, logger: Logger, new_nodes: list[BnB_Node]) -> None:
        if self.root_upper_bound is None:
            self.root_upper_bound = self.incumbent.value
            self.seconds_to_final_incumbent = 0.0
        value_before = self.incumbent.value
        super().update_bounds_and_prune(logger, new_nodes)
        if self.incumbent.value < value_before:
            self.seconds_to_final_incumbent = time.perf_counter() - self.solve_start


class LR_ChildHeuristicTree(ChildHeuristicMixin, LR_BnB_Tree):
    pass


class DD_ChildHeuristicTree(ChildHeuristicMixin, DD_BnB_Tree):
    pass


class Solver(NamedTuple):
    name: str
    tree_class: type[ChildHeuristicMixin]
    # keyword arguments of the tree constructor besides problem and variant
    tree_kwargs: dict
    # keyword arguments of tree.solve() besides time_limit and verbose
    solve_kwargs: dict


SOLVERS = [
    Solver(
        "lr", LR_ChildHeuristicTree, {},
        {"root_max_iterations": ROOT_MAX_ITERATIONS,
         "child_max_iterations": CHILD_MAX_ITERATIONS,
         "multiplier_initialization_type": MULTIPLIER_SEED,
         "eta_rel": ETA_REL}
    ),
    Solver("dd", DD_ChildHeuristicTree, {"warm_start_enabled": DD_WARM_START}, {})
]


def get_gap(solution_value: float, lower_bound: float, solved: bool) -> float:
    """returns the remaining optimality gap, 0 if the optimality of the incumbent was proven"""
    if solution_value == 0.0 or solution_value == float("inf"):
        return float("nan")
    if solved:
        return 0.0
    return max(solution_value - lower_bound, 0.0) / abs(solution_value)


def run_variant(problem: UFLPP, solver: Solver, variant: Variant) -> list:
    tree = solver.tree_class(problem, variant, **solver.tree_kwargs)
    start = time.perf_counter()
    solution = tree.solve(time_limit=TIME_LIMIT, verbose=False, **solver.solve_kwargs)
    seconds = time.perf_counter() - start
    gap = get_gap(solution.value, tree.lower_bound, tree.solved)
    return [
        solver.name, variant.name, problem.name, problem.n_facilities, problem.n_customers,
        f"{seconds:.3f}", int(tree.solved), tree.node_counts["n_popped"],
        tree.node_counts["n_evaluated"], tree.node_counts["n_pruned"],
        f"{solution.value:.6f}", f"{tree.lower_bound:.6f}", f"{gap:.8f}",
        f"{tree.root_upper_bound:.6f}", f"{tree.seconds_to_final_incumbent:.3f}",
        tree.ub_improvements, tree.heuristic_calls, f"{tree.heuristic_seconds:.3f}",
        f"{tree.heuristic_seconds / seconds:.5f}"
    ]


def main() -> None:
    # expects exactly one argument, 0 selects LR_BnB_Tree, 1 selects DD_BnB_Tree
    if len(sys.argv) != 2 or sys.argv[1] not in ("0", "1"):
        print(f"Please specify exactly one argument out of (0, 1)!")
        sys.exit()
    solver = SOLVERS[int(sys.argv[1])]

    makedirs(LOG_DIRECTORY, exist_ok=True)
    stamp = time.strftime("%m_%d_%H_%M")
    output_path = path.join(LOG_DIRECTORY, f"{OUTPUT_STEM}_{solver.name}_{stamp}.csv")

    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)

        for problem in load_problems_from_folder(TUNING_INSTANCES_DIRECTORY):
            print(f"{problem.name} ({problem.n_facilities}x{problem.n_customers})")
            for variant in VARIANTS:
                writer.writerow(run_variant(problem, solver, variant))
                file.flush()
                print(f"    finished with {variant.name}")


if __name__ == "__main__":
    main()
