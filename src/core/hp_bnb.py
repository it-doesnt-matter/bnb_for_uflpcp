from core.uflpp import UFLPP, Solution
from core.mip_solver import ReusableUFLPRelaxation
from core.timed_logger import Logger
from core.fixations import Fixations
import numpy as np
import os.path as path
import time
import sys
from core.heuristics import greedy_interchange, stingy_interchange


class HP_BnB_Node:
    def __init__(
        self,
        problem: UFLPP,
        fixations: Fixations,
        local_open_costs: np.ndarray | None = None,
        local_serve_costs: np.ndarray | None = None,
        lower_bound: float | None = None,
        relaxation_model: ReusableUFLPRelaxation | None = None
    ) -> None:
        self.problem = problem
        self.fixations = fixations
        self.relaxation_model = relaxation_model
        self.relaxation_solution = None
        self.feasible_solution = None
        # the lower bound inherited from the parent (None for the root) until
        # compute_lower_bound() replaces it with the node's own one
        self.lower_bound = lower_bound
        # violations are stored as two parallel arrays of equal length
        # one entry per violated customer
        # i.e., the pair (violation_customers[k], violation_facilities[k]) describes one violation
        # violation_customers[k] is a customer whose relaxation assignment is not
        # their most-preferred facility among the opened ones
        # violation_facilities[k] is that most-preferred opened facility, i.e.,
        # where customer violation_customers[k] would actually want to go
        self.violation_customers = None
        self.violation_facilities = None
        # the cost arrays are shared with the parent or the problem
        # they are only copied if they get modified in update_local_costs()
        if local_open_costs is None:
            self.local_open_costs = self.problem.open_costs
        else:
            self.local_open_costs = local_open_costs

        if local_serve_costs is None:
            self.local_serve_costs = self.problem.serve_costs
        else:
            self.local_serve_costs = local_serve_costs

    def update_local_costs(self, fixed_close_facility: int) -> None:
        """updates the costs according to the preprocessing step when a facility is fixed closed"""
        rows = np.arange(self.problem.n_customers)

        parent_closed = self.fixations.is_closed.copy()
        parent_closed[fixed_close_facility] = False
        parent_pref_not_closed = ~parent_closed[self.problem.preferences]
        parent_first_rank = parent_pref_not_closed.argmax(axis=1)
        parent_target = self.problem.preferences[rows, parent_first_rank]

        affected = parent_target == fixed_close_facility
        if not affected.any():
            return

        new_pref_not_closed = ~self.fixations.is_closed[self.problem.preferences]
        new_first_rank = new_pref_not_closed.argmax(axis=1)
        new_target = self.problem.preferences[rows, new_first_rank]
        customers = rows[affected]
        targets = new_target[affected]

        # copy before modifying, the arrays are still shared with the parent node
        self.local_serve_costs = self.local_serve_costs.copy()
        self.local_open_costs = self.local_open_costs.copy()
        forced_costs = self.local_serve_costs[customers, targets]
        self.local_serve_costs[customers, targets] = 0.0
        np.add.at(self.local_open_costs, targets, forced_costs)

    def compute_lower_bound(self, time_limit: float = float("inf")) -> bool:
        """returns False if the relaxation is not solved to optimality within time_limit,
        the node then keeps its inherited lower bound and has no solution
        """
        solution, is_optimal = self.relaxation_model.solve(self.fixations, self.local_open_costs,
                                                           self.local_serve_costs, time_limit)
        if not is_optimal:
            return False
        self.relaxation_solution = solution
        self.relaxation_solution.openings = np.asarray(solution.openings, dtype=np.int64)
        self.relaxation_solution.assignments = np.asarray(solution.assignments, dtype=np.int64)
        self.lower_bound = self.relaxation_solution.value
        return True

    def set_preference_violations(self) -> None:
        is_open = np.zeros(self.problem.n_facilities, dtype=bool)
        is_open[self.relaxation_solution.openings] = True
        pref_open = is_open[self.problem.preferences]
        first_open_rank = pref_open.argmax(axis=1)
        rows = np.arange(self.problem.n_customers)
        preferred = self.problem.preferences[rows, first_open_rank]
        # a customer is violated when their most-preferred open facility is not
        # the one the relaxation assigned them to
        violated = preferred != self.relaxation_solution.assignments
        self.violation_customers = rows[violated]
        self.violation_facilities = preferred[violated]

    def derive_feasible_solution(self) -> None:
        """repairs a copy of the relaxation solution, the relaxation solution itself stays
        untouched since get_branching_facility() still needs it
        """
        if self.violation_customers is None:
            print("Violations not yet set!")
            sys.exit()

        assignments = self.relaxation_solution.assignments.copy()
        value = self.relaxation_solution.value
        if self.violation_customers.size > 0:
            violation_assignments = assignments[self.violation_customers]
            value += float(
                self.local_serve_costs[self.violation_customers, self.violation_facilities].sum()
                - self.local_serve_costs[self.violation_customers, violation_assignments].sum()
            )
            assignments[self.violation_customers] = self.violation_facilities

        # facilities that no customer uses anymore are closed
        # their open cost must be substracted from the objective value
        assigned_facilities = np.unique(assignments)
        unused_openings = np.setdiff1d(self.relaxation_solution.openings, assigned_facilities)
        value -= float(self.local_open_costs[unused_openings].sum())
        openings = np.intersect1d(self.relaxation_solution.openings, assigned_facilities)
        self.feasible_solution = Solution(openings, assignments, value)

    def get_branching_facility(self) -> int:
        if self.violation_customers is None:
            print("Violations not yet set!")
            sys.exit()

        is_open = np.zeros(self.problem.n_facilities, dtype=bool)
        is_open[self.relaxation_solution.openings] = True
        violation_ranks = self.problem.rank[self.violation_customers]
        violation_assignments = self.relaxation_solution.assignments[self.violation_customers]
        assigned_ranks = self.problem.rank[self.violation_customers, violation_assignments]
        is_removed_by = is_open[None, :] & (violation_ranks < assigned_ranks[:, None])
        removable_violation_counts = is_removed_by.sum(axis=0)
        return int(removable_violation_counts.argmax())


class HP_BnB_Tree:
    def __init__(self, problem: UFLPP) -> None:
        self.problem = problem
        self.nodes = []
        self.incumbent = None
        self.lower_bound = None
        # prefix_min_bounds[k] = min lower bound over self.nodes[:k + 1]
        # kept parallel to self.nodes so that we never have to min over self.nodes
        # to find the current lowest lower_bound
        self.prefix_min_bounds = []
        self.solved = False
        # n_popped: nodes popped from the stack
        # n_evaluated: nodes whose lower bound was computed
        # n_pruned: nodes who have been pruned
        self.node_counts = {"n_popped": 0, "n_evaluated": 0, "n_pruned": 0}

    def set_nodes(self, nodes: list[HP_BnB_Node]) -> None:
        """rebuilds self.nodes and prefix_min_bounds from scratch
        used in update_incumbent() after the incumbent improved
        """
        self.nodes = []
        self.prefix_min_bounds = []
        for node in nodes:
            self.push_node(node)

    def push_node(self, node: HP_BnB_Node) -> None:
        """appends node to self.nodes and extends prefix_min_bounds"""
        if self.prefix_min_bounds:
            prefix_min = min(self.prefix_min_bounds[-1], node.lower_bound)
        else:
            prefix_min = node.lower_bound
        self.prefix_min_bounds.append(prefix_min)
        self.nodes.append(node)

    def pop_node(self) -> HP_BnB_Node:
        """removes and returns the last node of self.nodes
        the remaining entries of prefix_min_bounds never depended on it, so they stay valid
        """
        self.prefix_min_bounds.pop()
        return self.nodes.pop()

    def solve(
        self,
        time_limit: float = float("inf"),
        verbose: bool = True,
        log_path: str | None = None
    ) -> Solution:
        deadline = time.perf_counter() + time_limit

        logger = Logger("preprocessing")
        # rank is used by the heuristics and the branching rule
        # base_forced_cost is not needed here
        self.problem.compute_rank()
        self.preprocess()

        relaxation_model = ReusableUFLPRelaxation(self.problem, discard_less_preferred=True)

        logger.start_new_section("greedy interchange")
        greedy_solution = greedy_interchange(self.problem)

        logger.start_new_section("stingy interchange")
        stingy_solution = stingy_interchange(self.problem)

        logger.start_new_section("root node handling")
        root_node = HP_BnB_Node(self.problem, Fixations.none_fixed(self.problem.n_facilities),
                                relaxation_model=relaxation_model)
        remaining_time = max(0.0, deadline - time.perf_counter())
        is_root_solved = root_node.compute_lower_bound(remaining_time)
        solutions = [greedy_solution, stingy_solution]
        if is_root_solved:
            self.node_counts["n_evaluated"] += 1
            root_node.set_preference_violations()
            root_node.derive_feasible_solution()
            self.lower_bound = root_node.lower_bound
            logger.register_lower_bound(self.lower_bound)
            solutions.append(root_node.feasible_solution)

        self.incumbent = min(solutions, key=lambda x: x.value)
        logger.register_upper_bound(self.incumbent.value)

        # a root that hit the time limit has no lower bound, so the tree stays empty
        if is_root_solved:
            if root_node.lower_bound > self.incumbent.value:
                self.node_counts["n_pruned"] += 1
            else:
                self.push_node(root_node)

        while self.nodes and time.perf_counter() < deadline:
            if verbose:
                next_node = self.nodes[-1]
                print((
                    f"iteration {self.node_counts['n_popped'] + 1} (lb: {self.lower_bound:_.3f}, "
                    f"node lb: {next_node.lower_bound:_.3f}, "
                    f"ub: {self.incumbent.value:_.3f}, nodes: {len(self.nodes)})"
                ))

            logger.start_new_section("node selection")
            node = self.pop_node()
            self.node_counts["n_popped"] += 1

            # the root is already evaluated, every other node is evaluated only now
            if node.relaxation_solution is None:
                logger.start_new_section("lower_bound_computation")
                remaining_time = max(0.0, deadline - time.perf_counter())
                is_node_solved = node.compute_lower_bound(remaining_time)
                if not is_node_solved:
                    # the node that hit the time limit goes back onto the stack with its
                    # inherited lower bound to keep the lower bound valid and the run unsolved
                    self.push_node(node)
                    break
                self.node_counts["n_evaluated"] += 1
                logger.start_new_section("feasibility test")
                node.set_preference_violations()
                logger.start_new_section("feasible solution derivation")
                node.derive_feasible_solution()
                logger.start_new_section("incumbent update and pruning")
                self.update_incumbent(logger, node.feasible_solution)

                if node.lower_bound > self.incumbent.value:
                    self.node_counts["n_pruned"] += 1
                    continue

            # prune by optimality
            if node.violation_customers.size == 0:
                self.node_counts["n_pruned"] += 1
                continue

            logger.start_new_section("branching")
            branching_facility = node.get_branching_facility()

            for branch in (Fixations.open, Fixations.close):
                logger.start_new_section("branch node setup")
                new_fixations = node.fixations.copy()
                branch(new_fixations, branching_facility)
                new_node = HP_BnB_Node(self.problem, new_fixations,
                                        node.local_open_costs, node.local_serve_costs,
                                        lower_bound=node.lower_bound,
                                        relaxation_model=node.relaxation_model)

                if branch is Fixations.close:
                    logger.start_new_section("local cost update")
                    new_node.update_local_costs(branching_facility)

                self.push_node(new_node)

            logger.start_new_section("lower bound update")
            self.update_lower_bound(logger)

        # nodes pruned at their pop since the last branching can still raise the lower bound
        # of an unsolved run
        logger.start_new_section("lower bound update")
        self.update_lower_bound(logger)

        self.n_nodes = self.node_counts["n_popped"]
        self.solved = is_root_solved and not self.nodes
        logger.start_new_section("")
        logger.register_key_value_pair("incumbent objective value", self.incumbent.value)
        logger.register_key_value_pair("solved", self.solved)
        logger.register_key_value_pair("node counts", self.node_counts)
        logger.register_peak_memory()
        if log_path is None:
            directory = path.join(path.dirname(__file__), "../../logs/hp_bnb")
            log_path = path.join(directory, f"hp_bnb_log_{int(time.time())}.json")
        logger.write_as_json(log_path)
        return self.incumbent

    def preprocess(self) -> None:
        # add each customer's serve cost for their favourite facility into that
        # facility's open cost, then set that serve cost to zero
        favorites = self.problem.preferences[:, 0]
        rows = np.arange(self.problem.n_customers)
        forced_costs = self.problem.serve_costs[rows, favorites]
        self.problem.serve_costs[rows, favorites] = 0.0
        np.add.at(self.problem.open_costs, favorites, forced_costs)

    def update_incumbent(self, logger: Logger, solution: Solution) -> None:
        if solution.value < self.incumbent.value:
            self.incumbent = solution
            logger.register_upper_bound(self.incumbent.value)
            remaining_nodes = [node for node in self.nodes
                               if node.lower_bound <= self.incumbent.value]
            self.node_counts["n_pruned"] += len(self.nodes) - len(remaining_nodes)
            self.set_nodes(remaining_nodes)

    def update_lower_bound(self, logger: Logger) -> None:
        if self.nodes and self.prefix_min_bounds[-1] > self.lower_bound:
            self.lower_bound = self.prefix_min_bounds[-1]
            logger.register_lower_bound(self.lower_bound)


