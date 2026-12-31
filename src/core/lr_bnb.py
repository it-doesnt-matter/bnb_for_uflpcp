import sys
import time
from collections.abc import Callable

import gurobipy as gp
from gurobipy import GRB

from core.uflpp import UFLPP, Solution
from core.bnb import BnB_Node, BnB_Tree
from core.combinatorial_LR import solve_LR_with_volume_algorithm
from core.fixations import Fixations
import numpy as np
from scipy.sparse import csr_array

# a free facility j is a branching candidate if EPSILON < convex_y[j] < 1 - EPSILON
# EPSILON is also the smallest estimated gain that enters a pseudocost score
EPSILON = 1e-6
# per-node limits of the probing
# the probing stops once LOOKAHEAD probed candidates in a row did not beat the best score so far
LOOKAHEAD = 8
# at most MAX_PROBED_CANDIDATES candidates are probed per node
MAX_PROBED_CANDIDATES = 100


def get_initial_multipliers(
    problem: UFLPP,
    # 0: lp seed, 1: min seed, 2: max seed
    multiplier_initialization_type: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """returns initial values for the Lagrangian multipliers lambda and mu
    mu is always zero and la is chosen by multiplier_initialization_type ()
    """
    mu = np.zeros((problem.n_customers, problem.n_facilities), dtype=np.float64)

    if multiplier_initialization_type == 0:
        model = gp.Model()
        model.setParam("Threads", 1)
        model.setParam("OutputFlag", 0)

        x = model.addMVar((problem.n_customers, problem.n_facilities))
        y = model.addMVar(problem.n_facilities)
        assignment = model.addConstr(x.sum(axis=1) == 1)
        for customer in range(problem.n_customers):
            model.addConstr(x[customer, :] <= y)
        model.setObjective(problem.open_costs @ y + (problem.serve_costs * x).sum(), GRB.MINIMIZE)
        model.optimize()

        la = np.asarray(assignment.Pi, dtype=np.float64)
        model.dispose()
    elif multiplier_initialization_type == 1:
        la = problem.serve_costs.min(axis=1)
    elif multiplier_initialization_type == 2:
        la = problem.serve_costs.max(axis=1)
    else:
        print("multiplier_initialization_type must have one of the following values: (0, 1, 2)!")
        sys.exit()

    return la, mu


class Pseudocosts:
    def __init__(self, n_facilities: int) -> None:
        self.psi_down = np.zeros(n_facilities, dtype=np.float64)
        self.psi_up = np.zeros(n_facilities, dtype=np.float64)
        self.eta_down = np.zeros(n_facilities, dtype=np.int64)
        self.eta_up = np.zeros(n_facilities, dtype=np.int64)

    def update(self, psi: np.ndarray, eta: np.ndarray, j: int, gain: float, fraction: float) -> None:
        # prevents fractions close to zero to inflate
        if fraction <= 1e-10:
            return
        # 1e-4 keeps a branching without gain from recording a zero pseudocost,
        # so the fractions still rank the candidates (SCIP's pseudocostdelta)
        unit = (gain + 1e-4) / fraction
        eta[j] += 1
        psi[j] += (unit - psi[j]) / eta[j]

    def update_down(self, j: int, gain: float, fraction: float) -> None:
        self.update(self.psi_down, self.eta_down, j, gain, fraction)

    def update_up(self, j: int, gain: float, fraction: float) -> None:
        self.update(self.psi_up, self.eta_up, j, gain, fraction)

    def get_psi(self, psi: np.ndarray, eta: np.ndarray) -> np.ndarray:
        # uninitialized pseudocosts get the average of the initialized ones or 1 if there are none
        is_initialized = eta > 0
        if not is_initialized.any():
            return np.ones_like(psi)
        return np.where(is_initialized, psi, psi[is_initialized].mean())

    def get_psi_down(self) -> np.ndarray:
        return self.get_psi(self.psi_down, self.eta_down)

    def get_psi_up(self) -> np.ndarray:
        return self.get_psi(self.psi_up, self.eta_up)


class LR_BnB_Node(BnB_Node):
    def __init__(
        self,
        problem: UFLPP,
        la: np.ndarray,
        mu: csr_array,
        fixations: Fixations | None = None,
        parent_branching_facility: int | None = None,
        parent_lower_bound: float | None = None,
        parent_convex_y_j: float | None = None
    ) -> None:
        super().__init__(problem, fixations)
        self.la = np.asarray(la, dtype=np.float64)
        # mu is zero for every preference constraint that does not bind,
        # which is most of them, so it is stored sparse
        self.mu = mu
        # the 3 following attributes are required to update the pseudocost
        self.parent_branching_facility = parent_branching_facility
        self.parent_convex_y_j = parent_convex_y_j
        self.parent_lower_bound = parent_lower_bound

    def apply_volume_algorithm(
        self,
        upper_bound: float,
        max_iterations: int,
        max_no_improve: int
    ) -> None:
        (
            self.relaxation_solution,
            self.la,
            mu,
            self.convex_y,
            self.open_lift
        ) = solve_LR_with_volume_algorithm(
            self.problem, upper_bound, self.fixations,
            self.la, self.mu.toarray(), max_iterations, max_no_improve
        )
        self.mu = csr_array(mu)
        self.lower_bound = self.relaxation_solution.value

    def get_local_search_seed(self) -> list[int]:
        # k = amount of facilities that the LR itself thinks should be open + a slack of 2
        k = min(self.problem.n_facilities, int(np.ceil(self.convex_y.sum())) + 2)
        # sorts convex_y in descending order
        sorting = np.argsort(-self.convex_y, kind="stable").tolist()
        return sorting[:k]

    def get_branching_candidates(self) -> np.ndarray:
        """returns the free facilities with a fractional convex_y"""
        free_facilities = np.flatnonzero(self.fixations.is_free)
        free_convex_y = self.convex_y[free_facilities]
        # don't include facilities that the relaxation already assigned "proper" values to
        is_fractional = (free_convex_y > EPSILON) & (free_convex_y < 1.0 - EPSILON)
        return free_facilities[is_fractional]

    def get_pseudocost_scores(self, pseudocosts: Pseudocosts, candidates: np.ndarray) -> np.ndarray:
        """returns the pseudocost score of each candidate"""
        fractions_down = self.convex_y[candidates]
        fractions_up = 1.0 - fractions_down
        pseudo_down = np.maximum(fractions_down * pseudocosts.get_psi_down()[candidates], EPSILON)
        pseudo_up = np.maximum(fractions_up * pseudocosts.get_psi_up()[candidates], EPSILON)
        return pseudo_down * pseudo_up


class LR_BnB_Tree(BnB_Tree):

    def __init__(self, problem: UFLPP) -> None:
        super().__init__(problem, "lr_bnb")
        self.pseudocosts = Pseudocosts(problem.n_facilities)
        # number of volume algorithm runs spent on probing
        self.n_probes = 0

    def solve(
        self,
        time_limit: float = float("inf"),
        root_max_iterations: int = 1000,
        child_max_iterations: int = 100,
        multiplier_initialization_type: int = 0,  # 0: lp seed, 1: min seed, 2: max seed
        eta_rel: int = 1,  # 0: pure pseudocost branching, 1: strong branching initialization
        verbose: bool = True,
        log_path: str | None = None,
        child_local_search_enabled: bool = True
    ) -> Solution:
        self.root_max_iterations = root_max_iterations
        self.child_max_iterations = child_max_iterations
        self.multiplier_initialization_type = multiplier_initialization_type
        self.eta_rel = eta_rel
        return super().solve(time_limit, verbose, log_path, child_local_search_enabled)

    def make_root_node(self, upper_bound: float) -> LR_BnB_Node:
        la, mu = self.get_initial_multipliers()
        root_node = LR_BnB_Node(self.problem, la, csr_array(mu))
        root_node.apply_volume_algorithm(upper_bound, self.root_max_iterations, 20)
        return root_node

    def make_child_node(self, parent: LR_BnB_Node, fixations: Fixations) -> LR_BnB_Node:
        # the volume algorithm copies its multipliers at entry, the parent's arrays stay untouched
        return LR_BnB_Node(
            self.problem, parent.la, parent.mu, fixations,
            parent_branching_facility=parent.branching_facility,
            parent_lower_bound=parent.lower_bound,
            parent_convex_y_j=float(parent.convex_y[parent.branching_facility])
        )

    def compute_lower_bound(self, node: LR_BnB_Node) -> None:
        node.apply_volume_algorithm(self.incumbent.value, self.child_max_iterations, 20)

        # pseudocost update
        j = node.parent_branching_facility
        gain = max(0.0, node.lower_bound - node.parent_lower_bound)
        if node.fixations.is_open[j]:
            self.pseudocosts.update_up(j, gain, 1.0 - node.parent_convex_y_j)
        else:
            self.pseudocosts.update_down(j, gain, node.parent_convex_y_j)

    def set_branching_facility(self, node: LR_BnB_Node) -> None:
        """sets the branching facility according to  reliability branching"""
        free_facilities = np.flatnonzero(node.fixations.is_free)
        if free_facilities.size == 0:
            node.branching_facility = None
            return
        candidates = node.get_branching_candidates()
        if candidates.size == 0:
            node.branching_facility = int(free_facilities[0])
            return
        if candidates.size == 1:
            node.branching_facility = int(candidates[0])
            return

        scores = node.get_pseudocost_scores(self.pseudocosts, candidates)
        best_score = scores.max()
        n_probed = 0
        n_unchanged = 0
        # the dense mu is only built once a candidate is probed
        mu = None
        for k in np.argsort(-scores, kind="stable").tolist():
            if n_probed == MAX_PROBED_CANDIDATES or n_unchanged == LOOKAHEAD:
                break
            j = int(candidates[k])
            needs_down = self.pseudocosts.eta_down[j] < self.eta_rel
            needs_up = self.pseudocosts.eta_up[j] < self.eta_rel
            if not (needs_down or needs_up):
                continue
            if mu is None:
                mu = node.mu.toarray()

            convex_y_j = float(node.convex_y[j])
            if needs_down:
                if time.perf_counter() >= self.deadline:
                    break
                gain = self.probe(node, mu, j, Fixations.close)
                self.pseudocosts.update_down(j, gain, convex_y_j)
            if needs_up:
                if time.perf_counter() >= self.deadline:
                    break
                gain = self.probe(node, mu, j, Fixations.open)
                self.pseudocosts.update_up(j, gain, 1.0 - convex_y_j)
            n_probed += 1

            scores[k] = node.get_pseudocost_scores(self.pseudocosts, candidates[k:k + 1])[0]
            if scores[k] > best_score:
                best_score = scores[k]
                n_unchanged = 0
            else:
                n_unchanged += 1

        node.branching_facility = int(candidates[int(np.argmax(scores))])

    def probe(
        self,
        node: LR_BnB_Node,
        mu: np.ndarray,
        j: int,
        branch: Callable[[Fixations, int], None]
    ) -> float:
        """returns how much the volume algorithm lifts the node's lower bound
        on the child that branch creates on facility j
        """
        fixations = node.fixations.copy()
        branch(fixations, j)
        solution, *_ = solve_LR_with_volume_algorithm(
            self.problem, self.incumbent.value, fixations, node.la, mu,
            self.child_max_iterations, 20,
            time_limit=max(self.deadline - time.perf_counter(), 0.0)
        )
        self.n_probes += 1
        return max(0.0, solution.value - node.lower_bound)

    def get_initial_multipliers(self) -> tuple[np.ndarray, np.ndarray]:
        return get_initial_multipliers(self.problem, self.multiplier_initialization_type)
