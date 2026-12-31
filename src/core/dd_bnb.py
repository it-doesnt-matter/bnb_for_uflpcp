from core.uflpp import UFLPP
from core.bnb import BnB_Node, BnB_Tree
from core.fixations import Fixations
from core.donation_dual import DonationDual
import numpy as np


class DD_BnB_Node(BnB_Node):
    def __init__(
        self,
        problem: UFLPP,
        fixations: Fixations | None = None,
        parent_dual_state: tuple | None = None
    ) -> None:
        super().__init__(problem, fixations)
        # (claims, donations, favorites) of the parent node, used to seed this node's ascent
        # None starts the ascent cold
        self.parent_dual_state = parent_dual_state
        self.dual_state = None

    def apply_ascent(self, upper_bound: float, solver: DonationDual, order_type: int) -> None:
        result = solver.solve(self.fixations, upper_bound=upper_bound,
                              parent_dual_state=self.parent_dual_state, order_type=order_type)
        self.lower_bound = result["lower_bound"]
        self.open_lift = result["slack_gain"]
        self.dual_state = result["state"]
        self.set_claim_mass(result["blocking_facilities"])

    def set_claim_mass(self, blocking_facilities: np.ndarray) -> None:
        """total claim of the customers the dual currently pins on each facility"""
        mass = np.zeros(self.problem.n_facilities)
        np.add.at(mass, blocking_facilities, self.dual_state[0])
        self.claim_mass = mass

    def get_local_search_seed(self) -> list[int]:
        # fixed-open facilities plus the free ones whose pool the claims have paid off
        openings = np.flatnonzero(
            self.fixations.is_open | (self.fixations.is_free & (self.open_lift <= 0.0))
        )
        if openings.size == 0 and self.fixations.is_free.any():
            candidates = np.flatnonzero(self.fixations.is_free)
            openings = candidates[[int(np.argmin(self.open_lift[candidates]))]]
        return [int(j) for j in openings]

    def set_branching_facility(self) -> None:
        not_fixed_facs = np.flatnonzero(self.fixations.is_free)
        if not_fixed_facs.size == 0:
            self.branching_facility = None
        elif not_fixed_facs.size == 1:
            self.branching_facility = int(not_fixed_facs[0])
        else:
            mass = self.claim_mass[not_fixed_facs]
            zero_slack = self.open_lift[not_fixed_facs] <= 0.0
            if zero_slack.any():
                mass = np.where(zero_slack, mass, -1.0)
            self.branching_facility = int(not_fixed_facs[int(np.argmax(mass))])


class DD_BnB_Tree(BnB_Tree):

    def __init__(
        self,
        problem: UFLPP,
        warm_start_enabled: bool = False,
        order_type: int = 2
    ) -> None:
        super().__init__(problem, "dd_bnb")
        self.solver = DonationDual(problem)
        self.warm_start_enabled = warm_start_enabled
        self.order_type = order_type

    def make_root_node(self, upper_bound: float) -> DD_BnB_Node:
        root_node = DD_BnB_Node(self.problem)
        root_node.apply_ascent(upper_bound, self.solver, self.order_type)
        return root_node

    def make_child_node(self, parent: DD_BnB_Node, fixations: Fixations) -> DD_BnB_Node:
        parent_dual_state = parent.dual_state if self.warm_start_enabled else None
        return DD_BnB_Node(self.problem, fixations, parent_dual_state)

    def compute_lower_bound(self, node: DD_BnB_Node) -> None:
        node.apply_ascent(self.incumbent.value, self.solver, self.order_type)

    def set_branching_facility(self, node: DD_BnB_Node) -> None:
        node.set_branching_facility()
