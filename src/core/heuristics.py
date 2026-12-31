from core.uflpp import UFLPP, Solution
from core.fixations import Fixations
from typing import NamedTuple
import numpy as np
import time


def get_fixed_masks(fixations: Fixations | None, n_facilities: int) -> tuple[np.ndarray, np.ndarray]:
    if fixations is None:
        return np.zeros(n_facilities, dtype=bool), np.zeros(n_facilities, dtype=bool)
    return fixations.is_open, fixations.is_closed


def compute_assignments_and_alternatives(
    problem: UFLPP, is_open: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """compute favorite and second-favorite open facility per customer, -1 where none exists"""
    n_open = np.count_nonzero(is_open)
    assignments = np.full(problem.n_customers, -1, dtype=np.int64)
    best_alternatives = np.full(problem.n_customers, -1, dtype=np.int64)

    if n_open >= 1:
        rows = np.arange(problem.n_customers)
        is_open_by_rank = is_open[problem.preferences]
        favorite_open_rank = np.argmax(is_open_by_rank, axis=1)
        assignments = problem.preferences[rows, favorite_open_rank]

        if n_open >= 2:
            is_open_by_rank[rows, favorite_open_rank] = False
            second_open_rank = np.argmax(is_open_by_rank, axis=1)
            best_alternatives = problem.preferences[rows, second_open_rank]

    return assignments, best_alternatives


def get_open_savings(problem: UFLPP, is_open: np.ndarray) -> np.ndarray:
    """savings[j] = reduction in total cost from opening facility j
    negative value --> opening j worsens the solution
    -inf for already-open facilities
    """
    assignments = problem.compute_assignments(is_open)
    rows = np.arange(problem.n_customers)

    is_assigned = assignments >= 0
    current_ranks = np.where(is_assigned, problem.rank[rows, assignments], problem.n_facilities)
    current_costs = np.where(is_assigned, problem.serve_costs[rows, assignments], 0.0)

    would_switch = problem.rank < current_ranks[:, None]
    cost_reduction = np.where(would_switch, current_costs[:, None] - problem.serve_costs, 0.0)
    savings = cost_reduction.sum(axis=0) - problem.open_costs
    savings[is_open] = -np.inf
    return savings


def get_close_savings(problem: UFLPP, is_open: np.ndarray) -> np.ndarray:
    """savings[j] = reduction in total cost from closing facility j
    negative value --> closing j worsens the solution
    -inf for facilities that are not open
    """
    assignments, best_alternatives = compute_assignments_and_alternatives(problem, is_open)
    rows = np.arange(problem.n_customers)

    # a customer without an alternative is left unserved when their assigned facility closes
    # that facility can't be closed (-inf via an infinite alternative cost)
    has_alternative = best_alternatives >= 0
    alt_costs = np.where(has_alternative, problem.serve_costs[rows, best_alternatives], np.inf)

    savings = problem.open_costs.astype(np.float64).copy()
    contrib = problem.serve_costs[rows, assignments] - alt_costs
    np.add.at(savings, assignments, contrib)

    savings[~is_open] = -np.inf
    return savings


def get_swap_savings(problem: UFLPP, is_open: np.ndarray) -> np.ndarray:
    """savings[c, o] = reduction in total cost from closing facility c and opening facility o
    negative value --> the swap worsens the solution
    -inf on rows of closed facilities and columns of open ones
    """
    assignments, best_alternatives = compute_assignments_and_alternatives(problem, is_open)
    rows = np.arange(problem.n_customers)

    current_costs = problem.serve_costs[rows, assignments]
    current_ranks = problem.rank[rows, assignments]
    # a customer without an alternative is modelled as having one at rank n_facilities
    # i.e., every real facility is preferred over it, with cost 0
    has_alternative = best_alternatives >= 0
    alt_costs = np.where(has_alternative, problem.serve_costs[rows, best_alternatives], 0.0)
    alt_ranks = np.where(has_alternative, problem.rank[rows, best_alternatives], problem.n_facilities)

    open_serve_savings = np.where(problem.rank < current_ranks[:, None],
                                  current_costs[:, None] - problem.serve_costs, 0.0)
    open_savings = open_serve_savings.sum(axis=0) - problem.open_costs

    close_savings = problem.open_costs.astype(np.float64).copy()
    np.add.at(close_savings, assignments, current_costs - alt_costs)

    # the open costs are already exact: close_savings[c] holds +open_costs[c] and
    # open_savings[o] holds -open_costs[o], but the serve costs still need a fix

    # for a customer i assigned to c, the swap (c, o) sends i to o if they prefer o over
    # their alternative, else to the alternative, so the actual serve-cost saving of i is
    #     current_costs[i] - serve_costs[i, o]   if rank[i, o] < alt_ranks[i]
    #     current_costs[i] - alt_costs[i]        otherwise
    # so far i contributes two shares:
    #     open_serve_savings[i, o]         via open_savings[o], a move from c to o if i
    #                                      prefers o over c, so i's move away from c is counted twice
    #     current_costs[i] - alt_costs[i]  via close_savings[c], a move to the alternative
    #                                      even if i prefers o over it
    # correction[i, o] repairs this by removing the open_serve_savings share and
    # adding alt_costs[i] - serve_costs[i, o] when i prefers o over the alternative,
    # which turns the close_savings share into current_costs[i] - serve_costs[i, o]
    correction = np.where(problem.rank < alt_ranks[:, None],
                          alt_costs[:, None] - problem.serve_costs, 0.0)
    correction = correction - open_serve_savings
    interaction = np.zeros((problem.n_facilities, problem.n_facilities))
    np.add.at(interaction, assignments, correction)

    savings = close_savings[:, None] + open_savings[None, :] + interaction
    savings[~is_open, :] = -np.inf
    savings[:, is_open] = -np.inf
    return savings


def try_remove(problem: UFLPP, is_open: np.ndarray, fixed_open: np.ndarray | None = None) -> float:
    """closes the facility with the largest positive saving, returns that saving (0.0 if none)"""
    if is_open.sum() < 2:
        return 0.0
    savings = get_close_savings(problem, is_open)
    if fixed_open is not None:
        savings[fixed_open] = -np.inf
    best_j = int(np.argmax(savings))
    best_saving = float(savings[best_j])
    if best_saving > 0.0:
        is_open[best_j] = False
        return best_saving
    return 0.0


def try_add(problem: UFLPP, is_open: np.ndarray, fixed_closed: np.ndarray | None = None) -> float:
    """opens the facility with the largest positive saving, returns that saving (0.0 if none)"""
    savings = get_open_savings(problem, is_open)
    if fixed_closed is not None:
        savings[fixed_closed] = -np.inf
    best_j = int(np.argmax(savings))
    best = float(savings[best_j])
    if best > 0.0:
        is_open[best_j] = True
        return best
    return 0.0


def try_swap(
    problem: UFLPP,
    is_open: np.ndarray,
    fixed_open: np.ndarray | None = None,
    fixed_closed: np.ndarray | None = None
) -> float:
    """performs the swap with the largest positive saving, returns that saving (0.0 if none)"""
    if not is_open.any():
        return 0.0
    savings = get_swap_savings(problem, is_open)
    if fixed_open is not None:
        savings[fixed_open, :] = -np.inf
    if fixed_closed is not None:
        savings[:, fixed_closed] = -np.inf
    # np.argmax returns an index for the flattened array
    # divmod converts the flattened index into the form (row, column) = (close, open)
    best_close, best_open = divmod(int(np.argmax(savings)), problem.n_facilities)
    best_savings = float(savings[best_close, best_open])
    if best_savings <= 0.0:
        return 0.0
    is_open[best_close] = False
    is_open[best_open] = True
    return best_savings


def greedy_construction(problem: UFLPP, fixations: Fixations | None = None) -> np.ndarray:
    """starts from the fixed-open facilities and adds the best facility until
    the total cost doesn't improve anymore
    """
    fixed_open, fixed_closed = get_fixed_masks(fixations, problem.n_facilities)
    is_open = fixed_open.copy()

    # if no facility is open, we force an opening, since no facility pays off against the empty set
    if not is_open.any():
        savings = np.where(fixed_closed, -np.inf, get_open_savings(problem, is_open))
        best_j = int(np.argmax(savings))
        if np.isfinite(savings[best_j]):
            is_open[best_j] = True

    while try_add(problem, is_open, fixed_closed) > 0.0:
        pass
    return is_open


def stingy_construction(problem: UFLPP, fixations: Fixations | None = None) -> np.ndarray:
    """starts from all non-fixed-closed facilities and removes the best facility until
    the total cost doesn't improve anymore
    """
    fixed_open, fixed_closed = get_fixed_masks(fixations, problem.n_facilities)
    is_open = ~fixed_closed

    while try_remove(problem, is_open, fixed_open) > 0.0:
        pass
    return is_open


def descend(
    problem: UFLPP,
    is_open: np.ndarray,
    fixed_open: np.ndarray | None = None,
    fixed_closed: np.ndarray | None = None,
    swap_only: bool = False
) -> None:
    """descends in place to a local optimum of the add/remove/swap neighbourhood
    swap_only drops the add and remove moves, which is HP's interchange heuristic
    """
    while True:
        improved = False

        if not swap_only:
            while try_remove(problem, is_open, fixed_open) > 0.0:
                improved = True

            while try_add(problem, is_open, fixed_closed) > 0.0:
                improved = True

        while try_swap(problem, is_open, fixed_open, fixed_closed) > 0.0:
            improved = True

        if not improved:
            return


def prepare_starting_point(
    problem: UFLPP,
    starting_point: list[int] | np.ndarray,
    fixed_open: np.ndarray,
    fixed_closed: np.ndarray
) -> np.ndarray:
    """turns a list of facilities or an is_open array into a fresh is_open array
    that respects the fixations and has at least one open facility
    """
    starting_point = np.asarray(starting_point)
    if starting_point.dtype == bool:
        is_open = starting_point.copy()
    else:
        is_open = np.zeros(problem.n_facilities, dtype=bool)
        if starting_point.size > 0:
            is_open[starting_point.astype(np.int64)] = True
    # the starting point must respect the fixations
    is_open |= fixed_open
    is_open &= ~fixed_closed
    # descend never opens a facility from an empty set, so the first opening is forced
    if not is_open.any():
        savings = np.where(fixed_closed, -np.inf, get_open_savings(problem, is_open))
        is_open[int(np.argmax(savings))] = True
    return is_open


def local_search(
    problem: UFLPP,
    starting_point: list[int] | np.ndarray,
    fixations: Fixations | None = None
) -> Solution:
    """descends once from starting_point"""
    fixed_open, fixed_closed = get_fixed_masks(fixations, problem.n_facilities)
    is_open = prepare_starting_point(problem, starting_point, fixed_open, fixed_closed)
    descend(problem, is_open, fixed_open, fixed_closed)
    return problem.convert_to_solution(is_open)


def interchange(
    problem: UFLPP,
    starting_point: list[int] | np.ndarray,
    fixations: Fixations | None = None
) -> Solution:
    fixed_open, fixed_closed = get_fixed_masks(fixations, problem.n_facilities)
    is_open = prepare_starting_point(problem, starting_point, fixed_open, fixed_closed)
    descend(problem, is_open, fixed_open, fixed_closed, swap_only=True)
    return problem.convert_to_solution(is_open)


def greedy_interchange(problem: UFLPP, fixations: Fixations | None = None) -> Solution:
    greedy_solution = greedy_construction(problem, fixations)
    return interchange(problem, greedy_solution, fixations)


def stingy_interchange(problem: UFLPP, fixations: Fixations | None = None) -> Solution:
    stingy_solution = stingy_construction(problem, fixations)
    return interchange(problem, stingy_solution, fixations)


def shake(
    problem: UFLPP,
    is_open: np.ndarray,
    k: int,
    rng: np.random.Generator,
    fixed_open: np.ndarray,
    fixed_closed: np.ndarray
) -> np.ndarray:
    """flips k free facilities of is_open at random and returns the perturbed copy
    the result has at least one facility open
    """
    free = np.flatnonzero(~(fixed_open | fixed_closed))
    if free.size == 0:
        return is_open.copy()

    shaken = is_open.copy()
    flipped = rng.choice(free, size=min(k, free.size), replace=False)
    shaken[flipped] = ~shaken[flipped]
    if not shaken.any():
        shaken[rng.choice(free)] = True
    return shaken


def swap_shake(
    problem: UFLPP,
    is_open: np.ndarray,
    k: int,
    rng: np.random.Generator,
    fixed_open: np.ndarray,
    fixed_closed: np.ndarray
) -> np.ndarray:
    """closes k random open facilities, opens k random closed ones and returns the perturbed copy
    only free facilities are touched and fewer than k where fewer exist
    the result has at least one facility open
    """
    closable = np.flatnonzero(is_open & ~fixed_open)
    openable = np.flatnonzero(~is_open & ~fixed_closed)

    shaken = is_open.copy()
    shaken[rng.choice(closable, size=min(k, closable.size), replace=False)] = False
    shaken[rng.choice(openable, size=min(k, openable.size), replace=False)] = True
    if not shaken.any() and closable.size > 0:
        shaken[rng.choice(closable)] = True
    return shaken


class VNSResult(NamedTuple):
    solution: Solution
    shakes: int
    # if False, it was stopped by max_no_improve
    stopped_on_time_limit: bool


def variable_neighborhood_search(
    problem: UFLPP,
    starting_point: list[int] | np.ndarray,
    fixations: Fixations | None = None,
    seed: int = 0,
    max_no_improve: int = 300,
    k_max: int | None = None,
    time_limit: float = float("inf"),
    use_swap_shake: bool = False
) -> VNSResult:
    """descends from starting_point, then repeatedly shakes the incumbent and descends again
    a shake flips k random free facilities, with use_swap_shake it closes k random open
    facilities and opens k random closed ones instead
    """
    fixed_open, fixed_closed = get_fixed_masks(fixations, problem.n_facilities)
    if k_max is None:
        k_max = min(max(problem.n_facilities // 3, 2), 30)
    rng = np.random.default_rng(seed)
    deadline = time.perf_counter() + time_limit

    incumbent = prepare_starting_point(problem, starting_point, fixed_open, fixed_closed)
    descend(problem, incumbent, fixed_open, fixed_closed)
    incumbent_value = problem.get_total_cost(incumbent)

    shakes = 0
    k = 2
    no_improve = 0
    while no_improve < max_no_improve and time.perf_counter() < deadline:
        if use_swap_shake:
            # closing more facilities than the incumbent has open is impossible, so k stops there
            n_closable = int((incumbent & ~fixed_open).sum())
            k_limit = min(k_max, max(n_closable, 2))
            candidate = swap_shake(problem, incumbent, k, rng, fixed_open, fixed_closed)
        else:
            k_limit = k_max
            candidate = shake(problem, incumbent, k, rng, fixed_open, fixed_closed)
        descend(problem, candidate, fixed_open, fixed_closed)
        shakes += 1

        candidate_value = problem.get_total_cost(candidate)
        if candidate_value < incumbent_value:
            incumbent = candidate
            incumbent_value = candidate_value
            k = 2
            no_improve = 0
        else:
            k = 2 if k >= k_limit else k + 1
            no_improve += 1

    stopped_on_time_limit = no_improve < max_no_improve
    return VNSResult(problem.convert_to_solution(incumbent), shakes, stopped_on_time_limit)
