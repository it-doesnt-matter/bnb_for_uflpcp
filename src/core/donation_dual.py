import sys

import numpy as np

from core.fixations import Fixations
from core.uflpp import UFLPP

# a claim step or a donation below this is a rounding residue of a slack that is already exhausted
# without it the wave loop runs to its 20000 safeguard
STEP_TOLERANCE = 1e-9


class DonationDual:
    def __init__(self, problem: UFLPP) -> None:
        self.problem = problem
        row = np.arange(self.problem.n_customers)[:, None]
        self.serve_costs_by_rank = np.ascontiguousarray(
            problem.serve_costs[row, self.problem.preferences], dtype=np.float64
        )

    def get_visit_order(
        self,
        order_type: int = 2,
        claims: np.ndarray | list[float] | None = None,
        effective_costs: np.ndarray | list[float] | None = None,
        window_starts: np.ndarray | None = None
    ) -> list[int]:
        # descending serving cost of favorite facility
        if order_type == 0:
            return np.argsort(-self.serve_costs_by_rank[:, 0], kind="stable").tolist()
        # ascending serving cost of favorite facility
        elif order_type == 1:
            return np.argsort(self.serve_costs_by_rank[:, 0], kind="stable").tolist()
        # natural order (ascending indices)
        elif order_type == 2:
            return list(range(self.problem.n_customers))
        # ascending number of breakpoints reached
        # this needs to be recomputed for each wave
        elif order_type == 3:
            claims_np = np.asarray(claims)
            costs_np = np.asarray(effective_costs)
            starts = np.asarray(window_starts)
            customer_of_entry = np.repeat(
                np.arange(self.problem.n_customers), np.diff(starts)
            )
            reached = costs_np <= claims_np[customer_of_entry]
            n_breakpoints_reached = np.bincount(
                customer_of_entry, weights=reached, minlength=self.problem.n_customers
            )
            return np.argsort(n_breakpoints_reached, kind="stable").tolist()
        else:
            print("order_type must have one of the following values: (0, 1, 2, 3)!")
            sys.exit()

    def get_windows(
        self, is_open: np.ndarray, is_closed: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        is_open_by_rank = is_open[self.problem.preferences]
        has_anchor = is_open_by_rank.any(axis=1)
        anchor_rank = np.where(
            has_anchor, is_open_by_rank.argmax(axis=1), self.problem.n_facilities
        )
        rank_row = np.arange(self.problem.n_facilities)[None, :]
        is_in_window = (~is_closed[self.problem.preferences]) & (rank_row < anchor_rank[:, None])

        window_sizes = is_in_window.sum(axis=1)
        window_indices = np.flatnonzero(is_in_window.ravel())
        window_starts = np.zeros(self.problem.n_customers + 1, dtype=np.intp)
        np.cumsum(window_sizes, out=window_starts[1:])

        customer_rows = np.arange(self.problem.n_customers)
        capped_rank = np.minimum(anchor_rank, self.problem.n_facilities - 1)
        claim_cap = np.where(
            has_anchor, self.serve_costs_by_rank[customer_rows, capped_rank], float("inf")
        )
        anchor_facilities = np.where(
            has_anchor, self.problem.preferences[customer_rows, capped_rank], -1
        )
        window_facilities = self.problem.preferences.ravel()[window_indices]
        window_costs = self.serve_costs_by_rank.ravel()[window_indices]
        return (window_sizes, window_starts, window_costs, window_facilities, claim_cap,
                anchor_facilities)

    def ascend(
        self,
        window_starts: np.ndarray,
        window_costs: np.ndarray,
        window_facilities: np.ndarray,
        claim_cap: np.ndarray,
        has_window: np.ndarray,
        favorite_facilities: np.ndarray,
        claims: np.ndarray,
        donations: np.ndarray,
        effective_costs: np.ndarray,
        slacks: np.ndarray,
        fixed_open_cost: float,
        claim_sum: float,
        upper_bound: float,
        numpy_threshold: float,
        order_type: int = 2
    ) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
        effective_costs = effective_costs.astype(np.float64, copy=True)
        slacks = slacks.astype(np.float64, copy=True)
        # views on the same memory as the arrays
        # indexing them yields python floats, which the scalar loop needs to be fast
        claim_view = memoryview(claims)
        slack_view = memoryview(slacks)
        cost_list = effective_costs.tolist()
        window_starts_list = window_starts.tolist()
        window_facs_list = window_facilities.tolist()
        claim_cap_list = claim_cap.tolist()
        # a numpy call has a fixed overhead, so only wide windows are vectorized
        use_numpy = (np.diff(window_starts) >= numpy_threshold).tolist()
        if order_type != 3:
            visit_order = self.get_visit_order(order_type)

        settled = [False] * self.problem.n_customers
        # 200 and 20000 are safeguards
        # the loop is expected to exit through a break or return
        for _ in range(200):
            for _ in range(20000):
                if order_type == 3:
                    visit_order = self.get_visit_order(3, claims, effective_costs, window_starts)
                wave_moved = False
                for i in visit_order:
                    if settled[i]:
                        continue
                    window_start = window_starts_list[i]
                    window_end = window_starts_list[i + 1]
                    if window_start == window_end:
                        settled[i] = True
                        continue
                    claim_i = claim_view[i]
                    if use_numpy[i]:
                        entry_costs = effective_costs[window_start:window_end]
                        entry_facilities = window_facilities[window_start:window_end]
                        entry_slacks = slacks[entry_facilities]
                        gaps = entry_costs - claim_i
                        slack_limit = float(
                            np.where(gaps > 0.0, gaps + entry_slacks, entry_slacks).min()
                        )
                        costs_above_claim = entry_costs[entry_costs > claim_i]
                        next_breakpoint = (float(costs_above_claim.min()) if costs_above_claim.size > 0
                                           else float("inf"))
                    else:
                        slack_limit = float("inf")
                        next_breakpoint = float("inf")
                        for entry in range(window_start, window_end):
                            effective_cost = cost_list[entry]
                            gap = effective_cost - claim_i
                            if gap > 0.0:
                                allowed_step = gap + slack_view[window_facs_list[entry]]
                                if (claim_i < effective_cost < next_breakpoint):
                                    next_breakpoint = effective_cost
                            else:
                                allowed_step = slack_view[window_facs_list[entry]]
                            if allowed_step < slack_limit:
                                slack_limit = allowed_step
                    delta = slack_limit
                    margin = claim_cap_list[i] - claim_i
                    if margin < delta:
                        delta = margin
                    if next_breakpoint < float("inf"):
                        margin = next_breakpoint - claim_i
                        if margin < delta:
                            delta = margin
                    if delta > STEP_TOLERANCE:
                        new_claim = claim_i + delta
                        if use_numpy[i]:
                            slack_used_new = np.maximum(new_claim - entry_costs, 0.0)
                            slack_used_old = np.maximum(claim_i - entry_costs, 0.0)
                            slacks[entry_facilities] -= slack_used_new - slack_used_old
                        else:
                            for entry in range(window_start, window_end):
                                effective_cost = cost_list[entry]
                                if new_claim > effective_cost:
                                    slack_view[window_facs_list[entry]] -= (
                                        (new_claim - effective_cost)
                                        - (claim_i - effective_cost if claim_i > effective_cost else 0.0)
                                    )
                        claim_view[i] = new_claim
                        claim_sum += delta
                        wave_moved = True
                        if fixed_open_cost + claim_sum > upper_bound:
                            # the running sum drifts, so confirm exactly before pruning the node
                            claim_sum = float(claims.sum())
                            if fixed_open_cost + claim_sum > upper_bound:
                                return (True, claims, effective_costs, slacks)
                    else:
                        settled[i] = True
                if not wave_moved:
                    break
            # donation sweep (in place, so the views above stay valid)
            favorite_entries = window_starts[:-1][has_window]
            headroom = effective_costs[favorite_entries] - claims[has_window]
            donated = np.maximum(headroom, 0.0)
            donor_mask = donated > STEP_TOLERANCE
            if not donor_mask.any():
                break
            donor_entries = favorite_entries[donor_mask]
            effective_costs[donor_entries] -= donated[donor_mask]
            for entry, cost in zip(donor_entries.tolist(), effective_costs[donor_entries].tolist()):
                cost_list[entry] = cost
            donors = np.flatnonzero(has_window)[donor_mask]
            donations[donors] += donated[donor_mask]
            pool_increase = np.bincount(
                favorite_facilities[has_window][donor_mask],
                weights=donated[donor_mask],
                minlength=self.problem.n_facilities
            )
            slacks += pool_increase
            settled = [False] * self.problem.n_customers

        return (False, claims, effective_costs, slacks)

    def get_warm_start(
        self,
        parent_dual_state: tuple[np.ndarray, np.ndarray, np.ndarray],
        window_starts: np.ndarray,
        window_costs: np.ndarray,
        window_facilities: np.ndarray,
        customer_of_entry: np.ndarray,
        claim_cap: np.ndarray,
        has_window: np.ndarray,
        favorite_facilities: np.ndarray,
        cold_claims: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        warm_claims, warm_donations, warm_favorites = parent_dual_state
        keep = has_window & (warm_favorites == favorite_facilities)
        claims = np.where(keep, np.maximum(np.minimum(warm_claims, claim_cap), cold_claims), cold_claims)
        donations = np.where(keep, warm_donations, 0.0)

        effective_costs = window_costs.astype(np.float64, copy=True)
        favorite_entries = window_starts[:-1][keep]
        effective_costs[favorite_entries] -= donations[keep]

        pools = self.problem.open_costs + np.bincount(
            favorite_facilities[keep], weights=donations[keep],
            minlength=self.problem.n_facilities
        )
        charges = np.maximum(claims[customer_of_entry] - effective_costs, 0.0)
        slacks = pools - np.bincount(
            window_facilities, weights=charges, minlength=self.problem.n_facilities
        )
        if slacks.min() < 0.0:
            return None
        return claims, donations, effective_costs, slacks

    def solve(
        self,
        fixations: Fixations | None = None,
        upper_bound: float = float("inf"),
        numpy_threshold: float = 88,
        parent_dual_state: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        order_type: int = 2
    ) -> dict:
        if fixations is None:
            fixations = Fixations.none_fixed(self.problem.n_facilities)
        is_open = np.asarray(fixations.is_open, dtype=bool)
        is_closed = np.asarray(fixations.is_closed, dtype=bool)
        is_free = ~(is_open | is_closed)

        window_sizes, window_starts, window_costs, window_facilities, claim_cap, anchor_facilities = (
            self.get_windows(is_open, is_closed)
        )
        customer_of_entry = np.repeat(np.arange(self.problem.n_customers), window_sizes)
        has_window = window_sizes > 0
        n_entries = window_costs.size

        favorite_facilities = np.full(self.problem.n_customers, -1, dtype=np.int64)
        if n_entries > 0:
            favorite_facilities[has_window] = window_facilities[
                np.minimum(window_starts[:-1][has_window], n_entries - 1)
            ]

        cheapest_window_cost = np.full(self.problem.n_customers, float("inf"))
        nonempty_starts = window_starts[:-1][has_window]
        if nonempty_starts.size > 0:
            cheapest_window_cost[has_window] = np.minimum.reduceat(window_costs, nonempty_starts)

        claims = np.minimum(cheapest_window_cost, claim_cap)
        donations = np.zeros(self.problem.n_customers)
        effective_costs = window_costs.astype(np.float64, copy=True)
        slacks = self.problem.open_costs.astype(np.float64, copy=True)
        if parent_dual_state is not None and n_entries > 0:
            warm_start = self.get_warm_start(
                parent_dual_state, window_starts, window_costs, window_facilities,
                customer_of_entry, claim_cap, has_window, favorite_facilities, claims
            )
            if warm_start is not None:
                claims, donations, effective_costs, slacks = warm_start
        fixed_open_cost = float(self.problem.open_costs[is_open].sum())
        claim_sum = float(claims.sum())

        was_pruned = False
        if n_entries > 0:
            was_pruned, claims, effective_costs, slacks = self.ascend(
                window_starts, window_costs, window_facilities, claim_cap,
                has_window, favorite_facilities, claims, donations, effective_costs,
                slacks, fixed_open_cost, claim_sum, upper_bound, numpy_threshold, order_type,
            )

        np.maximum(slacks, 0.0, out=slacks)

        lower_bound = fixed_open_cost + float(claims.sum())

        slack_gain = np.zeros(self.problem.n_facilities)
        slack_gain[is_free] = slacks[is_free]

        blocking_facilities = np.where(anchor_facilities >= 0, anchor_facilities, 0).astype(np.int64)
        if n_entries > 0:
            blocked_entries = np.flatnonzero(effective_costs <= claims[customer_of_entry])
            if blocked_entries.size > 0:
                first_blocked = np.unique(customer_of_entry[blocked_entries], return_index=True)[1]
                blocking_facilities[customer_of_entry[blocked_entries[first_blocked]]] = (
                    window_facilities[blocked_entries[first_blocked]]
                )

        state = (claims.copy(), donations.copy(), favorite_facilities.copy())
        return {"lower_bound": lower_bound, "was_pruned": was_pruned, "claims": claims,
                "slack_gain": slack_gain, "blocking_facilities": blocking_facilities, "state": state}
