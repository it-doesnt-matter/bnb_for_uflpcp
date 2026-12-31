from core.uflpp import UFLPP, Solution
from core.timed_logger import Logger
from core.fixations import Fixations
from core.heuristics import greedy_construction, local_search, variable_neighborhood_search
import heapq
import os.path as path
import numpy as np
import time


class BnB_Node:

    def __init__(
        self,
        problem: UFLPP,
        fixations: Fixations | None = None
    ) -> None:
        self.problem = problem
        if fixations is None:
            self.fixations = Fixations.none_fixed(problem.n_facilities)
        else:
            self.fixations = fixations
        # signed bound lift used for reduced cost fixing
        # open_lift[j] > 0 --> forcing j open, lifts the lower bound by open_lift[j]
        # open_lift[j] < 0 --> forcing j closed, lifts the lower bound by -open_lift[j]
        self.open_lift = None
        self.relaxation_solution = None
        self.feasible_solution = None

    def __lt__(self, other: "BnB_Node") -> bool:
        return self.lower_bound < other.lower_bound

    def test_feasibility(self) -> None:
        if self.relaxation_solution is None:
            self.is_relaxation_solution_feasible = False
            return

        # assignment constraint broken
        if any(len(assignment) != 1 for assignment in self.relaxation_solution.assignments):
            self.is_relaxation_solution_feasible = False
            return
        assignments = np.array([assignment[0] for assignment in self.relaxation_solution.assignments],
                               dtype=np.int64)

        is_open = np.zeros(self.problem.n_facilities, dtype=bool)
        is_open[self.relaxation_solution.openings] = True
        # opening constraint broken
        if not is_open[assignments].all():
            self.is_relaxation_solution_feasible = False
            return
        # preference constraint broken
        rows = np.arange(self.problem.n_customers)
        first_open_rank = is_open[self.problem.preferences].argmax(axis=1)
        if (self.problem.rank[rows, assignments] != first_open_rank).any():
            self.is_relaxation_solution_feasible = False
            return

        self.is_relaxation_solution_feasible = True
        value = self.problem.get_total_cost(is_open, assignments)
        sorted_openings = sorted(self.relaxation_solution.openings)
        self.feasible_solution = Solution(sorted_openings, assignments.tolist(), value)

    def apply_reduced_cost_fixing(self, upper_bound: float) -> int:
        """returns the amount of facilities that were fixed"""
        if not self.fixations.is_free.any():
            return 0
        gap = upper_bound - self.lower_bound
        must_close = self.fixations.is_free & (np.maximum(0.0, self.open_lift) > gap)
        must_open = self.fixations.is_free & (np.maximum(0.0, -self.open_lift) > gap)
        close_list = np.flatnonzero(must_close)
        open_list = np.flatnonzero(must_open)
        for j in close_list:
            self.fixations.close(int(j))
        for j in open_list:
            self.fixations.open(int(j))
        return close_list.size + open_list.size

    def get_local_search_seed(self) -> list[int]:
        """returns a list of facilties that represent the starting point for the local_search"""
        raise NotImplementedError

    def derive_feasible_solution(self) -> None:
        # a fully fixed node has exactly one solution
        if not self.fixations.is_free.any():
            solution = self.problem.convert_to_solution(self.fixations.is_open)
        else:
            seed = self.get_local_search_seed()
            solution = local_search(self.problem, seed, self.fixations)

        if self.feasible_solution is not None and self.feasible_solution.value < solution.value:
            return
        else:
            self.feasible_solution = solution


class BnB_Tree:

    def __init__(self, problem: UFLPP, log_dir_name: str) -> None:
        self.problem = problem
        self.log_dir_name = log_dir_name
        self.nodes = None
        self.incumbent = None
        self.lower_bound = None
        self.solved = False
        # n_popped: nodes popped from the heap
        # n_evaluated: nodes whose lower bound was computed
        # n_pruned: nodes who have been pruned
        # (n_evaluated = n_popped + n_pruned (only if solved to optimality))
        self.node_counts = {"n_popped": 0, "n_evaluated": 0, "n_pruned": 0}
        # amount of times a facility has been fixed by reduced-cost fixing
        self.n_rcf = 0
        # the rest is set by solve()
        self.deadline = None
        self.child_local_search_enabled = None

    def make_root_node(self, upper_bound: float) -> BnB_Node:
        raise NotImplementedError

    def make_child_node(self, parent: BnB_Node, fixations: Fixations) -> BnB_Node:
        raise NotImplementedError

    def compute_lower_bound(self, node: BnB_Node) -> None:
        """sets node.lower_bound, node.open_lift and optionally node.relaxation_solution"""
        raise NotImplementedError

    def fix_by_reduced_costs(self, node: BnB_Node, upper_bound: float) -> tuple[bool, int]:
        """returns whether all facilities are fixed closed after the fixing
        and the amount of facilities that were fixed
        """
        n_fixed = node.apply_reduced_cost_fixing(upper_bound)
        self.n_rcf += n_fixed
        if node.fixations.is_closed.all():
            # RCF closed the last free facility --> infeasibility
            node.lower_bound = float("inf")
            return True, n_fixed
        return False, n_fixed

    def set_branching_facility(self, node: BnB_Node) -> None:
        raise NotImplementedError

    def derive_child_feasible_solution(self, node: BnB_Node) -> None:
        """runs the local search on node if child_local_search_enabled
        experiments override this function to test different heuristics
        """
        # a fully fixed node has exactly one solution, which is always evaluated
        is_fully_fixed = not node.fixations.is_free.any()
        if self.child_local_search_enabled or is_fully_fixed:
            node.derive_feasible_solution()
        elif node.feasible_solution is None:
            # update_bounds_and_prune expects a solution on every child
            node.feasible_solution = Solution([], [], float("inf"))

    def solve(
        self,
        time_limit: float = float("inf"),
        verbose: bool = True,
        log_path: str | None = None,
        child_local_search_enabled: bool = True
    ) -> Solution:
        self.deadline = time.perf_counter() + time_limit
        self.child_local_search_enabled = child_local_search_enabled

        logger = Logger("preprocessing")
        self.problem.compute_rank()
        self.problem.compute_base_forced_cost()

        logger.start_new_section("vns")
        vns_result = variable_neighborhood_search(
            self.problem, greedy_construction(self.problem),
            max_no_improve=300, time_limit=self.deadline - time.perf_counter(),
            use_swap_shake=False
        )
        heuristic_solution = vns_result.solution

        logger.start_new_section("root node handling")
        root_node = self.make_root_node(heuristic_solution.value)
        self.node_counts["n_evaluated"] += 1
        # registered before the reduced cost fixing, which sets the lower bound to inf
        # when it closes every facility
        self.lower_bound = root_node.lower_bound
        logger.register_lower_bound(self.lower_bound)
        if root_node.lower_bound <= heuristic_solution.value:
            self.fix_by_reduced_costs(root_node, heuristic_solution.value)
        root_node.test_feasibility()
        # the relaxation solution is only needed for the feasibility test
        # the node would otherwise keep it while it waits in self.nodes
        root_node.relaxation_solution = None
        root_node.derive_feasible_solution()

        solutions = [heuristic_solution, root_node.feasible_solution]
        self.incumbent = min(solutions, key=lambda x: x.value)
        logger.register_upper_bound(self.incumbent.value)

        if root_node.lower_bound > self.incumbent.value:
            self.nodes = []
            self.node_counts["n_pruned"] += 1
        else:
            self.nodes = [root_node]

        while self.nodes and time.perf_counter() < self.deadline:
            if verbose:
                next_node = self.nodes[0]
                print((
                    f"iteration {self.node_counts['n_popped'] + 1} (lb: {self.lower_bound:_.3f}, "
                    f"node lb: {next_node.lower_bound:_.3f}, "
                    f"ub: {self.incumbent.value:_.3f}, nodes: {len(self.nodes)})"
                ))

            logger.start_new_section("node selection")
            node = heapq.heappop(self.nodes)
            self.node_counts["n_popped"] += 1

            logger.start_new_section("branching")
            self.set_branching_facility(node)

            # fully fixed node --> nothing left to branch on
            if node.branching_facility is None:
                continue

            children = []
            for branch in (Fixations.open, Fixations.close):
                logger.start_new_section("branch node setup")
                new_fixations = node.fixations.copy()
                branch(new_fixations, node.branching_facility)
                # all facilities fixed closed --> empty solution space
                if new_fixations.is_closed.all():
                    continue
                new_node = self.make_child_node(node, new_fixations)

                logger.start_new_section("lower_bound_computation")
                self.compute_lower_bound(new_node)
                self.node_counts["n_evaluated"] += 1

                if new_node.lower_bound > self.incumbent.value:
                    self.node_counts["n_pruned"] += 1
                    continue

                logger.start_new_section("reduced cost fixing")
                are_all_fixed, _ = self.fix_by_reduced_costs(new_node, self.incumbent.value)
                if are_all_fixed:
                    self.node_counts["n_pruned"] += 1
                    continue

                logger.start_new_section("feasibility test")
                new_node.test_feasibility()
                new_node.relaxation_solution = None

                logger.start_new_section("feasible solution derivation")
                self.derive_child_feasible_solution(new_node)

                heapq.heappush(self.nodes, new_node)
                children.append(new_node)

            logger.start_new_section("bounds update and pruning")
            self.update_bounds_and_prune(logger, children)

        self.n_nodes = self.node_counts["n_popped"]
        self.solved = not self.nodes
        logger.start_new_section("")
        logger.register_key_value_pair("incumbent objective value", self.incumbent.value)
        logger.register_key_value_pair("solved", self.solved)
        logger.register_key_value_pair("node counts", self.node_counts)
        logger.register_key_value_pair("n_rcf", self.n_rcf)
        logger.register_peak_memory()
        if log_path is None:
            directory = path.join(path.dirname(__file__), f"../../logs/{self.log_dir_name}")
            file_name = f"{self.log_dir_name}_log_{self.problem.name}_{int(time.time())}.json"
            log_path = path.join(directory, file_name)
        logger.write_as_json(log_path)
        return self.incumbent

    def update_bounds_and_prune(self, logger: Logger, new_nodes: list[BnB_Node]) -> None:
        # only the just-created nodes can carry a better feasible solution
        # every older node's solution was already compared against the incumbent when it was created
        if new_nodes:
            incumbent_candidate = min((node.feasible_solution for node in new_nodes),
                                      key=lambda x: x.value)
            if incumbent_candidate.value < self.incumbent.value:
                self.incumbent = incumbent_candidate
                logger.register_upper_bound(self.incumbent.value)
                # self.nodes only has to be filtered again when the incumbent improves
                remaining_nodes = [node for node in self.nodes
                                   if node.lower_bound <= self.incumbent.value]
                self.node_counts["n_pruned"] += len(self.nodes) - len(remaining_nodes)
                heapq.heapify(remaining_nodes)
                self.nodes = remaining_nodes

        if self.nodes and self.nodes[0].lower_bound > self.lower_bound:
            self.lower_bound = self.nodes[0].lower_bound
            logger.register_lower_bound(self.lower_bound)
