from core.uflpp import UFLPP, Solution
from core.fixations import Fixations
import numpy as np
import time


class SubproblemContext:
    """cache for the quantities in the LR subproblem that depend only on the problem and fixations
    those quantities don't change and should be computed only once
    """
    def __init__(self, problem: UFLPP, fixations: Fixations) -> None:
        self.favorite_facs = problem.preferences[:, 0]
        self.favorite_is_open = fixations.is_open[self.favorite_facs]
        self.not_favorite_is_open = ~self.favorite_is_open
        self.cost_forced = problem.base_forced_cost * fixations.is_open
        # forced customers are those whose favorite facility is open
        self.forced_customers = np.flatnonzero(self.favorite_is_open)
        rows = np.arange(problem.n_customers)[:, None]
        self.serve_costs_by_rank = problem.serve_costs[rows, problem.preferences]
        self.flat_preferences = problem.preferences.ravel()


def to_rank_space(problem: UFLPP, by_facility: np.ndarray) -> np.ndarray:
    """turns a (n_customers, n_facilities) array indexed by facility into one indexed by rank"""
    return np.take_along_axis(by_facility, problem.preferences, axis=1)


def to_facility_space(problem: UFLPP, by_rank: np.ndarray) -> np.ndarray:
    """turns a (n_customers, n_facilities) array indexed by rank into one indexed by facility"""
    return np.take_along_axis(by_rank, problem.rank, axis=1)


def solve_subproblem(
    problem: UFLPP,
    fixations: Fixations,
    la: np.ndarray,
    mu_by_rank: np.ndarray,
    context: SubproblemContext
) -> tuple[Solution, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """solves the Lagrangian subproblem for given lambda and mu
    returns the solution, subgradients of lambda, subgradients of mu, y and
    the reduced costs of opening the facilities (here called j_cost_potentials)
    mu_by_rank and the returned subgradients_mu are in rank space, see SubproblemContext
    """
    la = np.asarray(la, dtype=np.float64)
    mu_by_rank = np.asarray(mu_by_rank, dtype=np.float64)

    # mu_suffix[i, r] = sum of mu_i over ranks >= r (reverse cumsum)
    mu_suffix = np.cumsum(mu_by_rank[:, ::-1], axis=1)[:, ::-1]

    # used only for customers whose favorite facility is not fixed open
    # other_costs[i, r] = the reduced cost of serving customer i at facility with rank r
    other_costs = context.serve_costs_by_rank - la[:, None] - mu_suffix
    # eligible cells are those with non-positive cost, their cost is what they contribute
    eligible_costs = np.minimum(other_costs, 0.0)
    forced_customers = context.forced_customers
    eligible_costs[forced_customers] = 0.0
    # j_cost_potentials[j] = reduced cost of opening facility j
    potential_contributions = mu_by_rank + eligible_costs
    potential_contributions[forced_customers] = 0.0
    j_cost_potentials = problem.open_costs + context.cost_forced + np.bincount(
        context.flat_preferences, weights=potential_contributions.ravel(), minlength=problem.n_facilities
    )

    y = np.zeros(problem.n_facilities, dtype=np.int64)
    y[fixations.is_open] = 1
    profitable_and_free = fixations.is_free & (j_cost_potentials < 0.0)
    y[profitable_and_free] = 1

    open_facs = fixations.is_open | profitable_and_free
    assignment_matrix = (other_costs <= 0.0) & open_facs[problem.preferences]
    # forced customers are assigned to their favorite (rank 0), which is open by definition
    assignment_matrix[forced_customers] = False
    assignment_matrix[forced_customers, 0] = True

    # forced customers' lambda is dropped (their assignment constraint is kept, not dualized)
    total_cost = float((j_cost_potentials * y).sum()) + float(la[context.not_favorite_is_open].sum())

    openings = np.flatnonzero(y == 1).tolist()
    # the assignments are not used by SO/VA, so instead of computing them in every iteration
    # they are computed once in SO/VA before returning the solution
    solution = Solution(openings, None, total_cost)
    solution.assignment_matrix = assignment_matrix

    subgradients_la = 1.0 - assignment_matrix.sum(axis=1)
    # x_prefix[i, r] = sum of x_i over ranks <= r
    x_prefix = np.cumsum(assignment_matrix, axis=1, dtype=np.float64)
    subgradients_mu = y[problem.preferences] - x_prefix
    subgradients_mu[forced_customers] = 0.0

    return solution, subgradients_la, subgradients_mu, y, j_cost_potentials


def set_assignments(problem: UFLPP, solution: Solution) -> None:
    # assignment_matrix is in rank space, map the assigned ranks back to facilities
    solution.assignments = [
        problem.preferences[i][solution.assignment_matrix[i]].tolist()
        for i in range(problem.n_customers)
    ]


def solve_LR_with_subgradient_optimization(
    problem: UFLPP,
    upper_bound: float,
    fixations: Fixations,
    la: np.ndarray,
    mu: np.ndarray,
    max_iterations: int = 6,
    max_no_improve: int = 4,
    upper_bound_factor: float = 1.05,
    beta: float = 2.0,
    beta_factor: float = 0.5,
    beta_min: float = 0.05,
    time_limit: float = float("inf"),
    stop_at_upper_bound: bool = True,
    # history collects data about the run
    history: list | None = None
) -> tuple[Solution, np.ndarray, np.ndarray]:
    la = np.array(la, dtype=np.float64, copy=True)
    # the mu passed as argument is in facility space
    # inside this function we only use the mu in rank space
    mu = to_rank_space(problem, np.asarray(mu, dtype=np.float64))

    local_incumbent = Solution([], [], float("-inf"))
    incumbent_la = None
    incumbent_mu = None
    rounds_since_last_improvement = 0

    start_time = time.perf_counter()
    deadline = start_time + time_limit

    # quantities depending only on porblem and fixations are constant across iterations
    context = SubproblemContext(problem, fixations)

    for k in range(max_iterations):
        solution, subgradients_la, subgradients_mu, _, _ = solve_subproblem(
            problem, fixations, la, mu, context
        )

        if solution.value > local_incumbent.value:
            local_incumbent = solution
            incumbent_la = la.copy()
            incumbent_mu = mu.copy()
            rounds_since_last_improvement = 0
        else:
            rounds_since_last_improvement += 1

        if history is not None:
            history.append({
                "k": k,
                "elapsed": time.perf_counter() - start_time,
                "incumbent": local_incumbent.value,
                "current": solution.value,
            })

        has_reached_ub = stop_at_upper_bound and solution.value >= upper_bound
        if has_reached_ub or time.perf_counter() >= deadline or k == max_iterations - 1:
            set_assignments(problem, local_incumbent)
            return (local_incumbent, incumbent_la, to_facility_space(problem, incumbent_mu))

        if rounds_since_last_improvement == max_no_improve:
            beta = max(beta * beta_factor, beta_min)
            rounds_since_last_improvement = 0

        dividend = beta * ((upper_bound_factor * upper_bound) - solution.value)
        is_blocked = (mu <= 0.0) & (subgradients_mu < 0.0)
        divisor = float((subgradients_la ** 2).sum()
                        + np.where(is_blocked, 0.0, subgradients_mu ** 2).sum())
        if divisor == 0.0:
            # zero subgradient --> current point is optimal for the relaxation
            set_assignments(problem, local_incumbent)
            return (local_incumbent, incumbent_la, to_facility_space(problem, incumbent_mu))
        alpha = dividend / divisor

        la = la + alpha * subgradients_la
        mu = np.maximum(0.0, mu + alpha * subgradients_mu)


def solve_LR_with_volume_algorithm(
    problem: UFLPP,
    upper_bound: float,
    fixations: Fixations,
    la: np.ndarray,
    mu: np.ndarray,
    max_iterations: int,
    max_no_improve: int = 20,
    upper_bound_factor: float = 1.05,
    alpha_max: float = 0.1,
    f_init: float = 0.1,
    f_decrease: float = 0.66,
    f_increase: float = 1.1,
    time_limit: float = float("inf"),
    stop_at_upper_bound: bool = True,
    # history collects data about the run
    history: list | None = None
) -> tuple[Solution, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    la = np.array(la, dtype=np.float64, copy=True)
    # the mu passed as argument is in facility space
    # inside this function we only use the mu in rank space
    mu = to_rank_space(problem, np.asarray(mu, dtype=np.float64))

    start_time = time.perf_counter()
    deadline = start_time + time_limit

    # compute quantities that are constant across iterations only once
    context = SubproblemContext(problem, fixations)

    # the step direction is the subgradient at the running average of all subproblem solutions so far
    # by linearity this equals the running average of the subgradients
    # which is how it is updated at the end of each iteration
    # at the first solve there is nothing to average yet
    # so the first subgradient is taken as the initial direction as is
    incumbent_solution, direction_la, direction_mu, y, incumbent_potentials = solve_subproblem(
        problem, fixations, la, mu, context
    )
    incumbent_la = la
    incumbent_mu = mu

    convex_y = y.astype(np.float64)

    current_f = f_init
    rounds_since_last_improvement = 0

    if history is not None:
        history.append({
            "k": 0,
            "elapsed": time.perf_counter() - start_time,
            "incumbent": incumbent_solution.value,
            "current": incumbent_solution.value,
            "n_open": int(y.sum())
        })

    for k in range(1, max_iterations):
        has_reached_ub = stop_at_upper_bound and incumbent_solution.value >= upper_bound
        if has_reached_ub or time.perf_counter() >= deadline:
            set_assignments(problem, incumbent_solution)
            return (incumbent_solution, incumbent_la, to_facility_space(problem, incumbent_mu),
                    convex_y, incumbent_potentials)

        step_numerator = current_f * (upper_bound_factor * upper_bound - incumbent_solution.value)
        is_blocked = (incumbent_mu <= 0.0) & (direction_mu < 0.0)
        step_denominator = float((direction_la ** 2).sum()
                                 + np.where(is_blocked, 0.0, direction_mu ** 2).sum())
        if step_denominator == 0.0:
            # zero subgradient --> current point is optimal for the relaxation
            set_assignments(problem, incumbent_solution)
            return (incumbent_solution, incumbent_la, to_facility_space(problem, incumbent_mu),
                    convex_y, incumbent_potentials)
        step = step_numerator / step_denominator

        current_la = incumbent_la + step * direction_la
        current_mu = np.maximum(0.0, incumbent_mu + step * direction_mu)

        current_solution, subgradients_la, subgradients_mu, y, current_potentials = solve_subproblem(
            problem, fixations, current_la, current_mu, context
        )

        delta_la = subgradients_la - direction_la
        delta_mu = subgradients_mu - direction_mu
        alpha_denominator = float((delta_la ** 2).sum() + (delta_mu ** 2).sum())
        if alpha_denominator == 0.0:
            alpha = alpha_max
        else:
            alpha_numerator = float((direction_la * delta_la).sum() + (direction_mu * delta_mu).sum())
            alpha_opt = - alpha_numerator / alpha_denominator
            alpha = min(alpha_max, alpha_opt) if alpha_opt > 0.0 else alpha_max / 10.0

        convex_y = (1.0 - alpha) * convex_y + alpha * y

        if current_solution.value > incumbent_solution.value:
            incumbent_la = current_la
            incumbent_mu = current_mu
            incumbent_solution = current_solution
            incumbent_potentials = current_potentials
            rounds_since_last_improvement = 0
            decider = (subgradients_la * direction_la).sum() + (subgradients_mu * direction_mu).sum()
            if decider >= 0.0:
                current_f = min(current_f * f_increase, 2.0)
        else:
            rounds_since_last_improvement += 1
            if rounds_since_last_improvement >= max_no_improve:
                # no lower limit on f
                current_f = current_f * f_decrease
                rounds_since_last_improvement = 0

        direction_la = alpha * subgradients_la + (1.0 - alpha) * direction_la
        direction_mu = alpha * subgradients_mu + (1.0 - alpha) * direction_mu

        if history is not None:
            history.append({
                "k": k,
                "elapsed": time.perf_counter() - start_time,
                "incumbent": incumbent_solution.value,
                "current": current_solution.value,
                "n_open": int(y.sum())
            })

    set_assignments(problem, incumbent_solution)
    return (incumbent_solution, incumbent_la, to_facility_space(problem, incumbent_mu),
            convex_y, incumbent_potentials)
