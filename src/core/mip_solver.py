import json
import time
from enum import Enum
from math import isclose
from os import makedirs, path, replace

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from core.fixations import Fixations
from core.uflpp import UFLPP, Solution

LOG_DIRECTORY = path.join(path.dirname(__file__), "..", "..", "logs", "gurobi")


class ProblemType(Enum):
    UFLPP = (True, True)
    UFLP = (True, False)   # preferences relaxed
    LPR = (False, True)    # linear programming relaxation

    def is_integral(self) -> bool:
        return self.value[0]

    def enforces_preferences(self) -> bool:
        return self.value[1]


def solve_UFLPP(
    problem: UFLPP,
    fixations: Fixations | None = None,
    local_open_costs: np.ndarray | None = None,
    local_serve_costs: np.ndarray | None = None,
    time_limit: float = float("inf"),
    log_path: str | None = None
) -> Solution:
    return solve(problem, ProblemType.UFLPP, fixations, local_open_costs,
                 local_serve_costs, time_limit, log_path)


def solve_UFLP_relaxation(
    problem: UFLPP,
    fixations: Fixations | None = None,
    local_open_costs: np.ndarray | None = None,
    local_serve_costs: np.ndarray | None = None,
    time_limit: float = float("inf"),
    log_path: str | None = None,
    discard_less_preferred: bool = False
) -> Solution:
    return solve(problem, ProblemType.UFLP, fixations, local_open_costs,
                 local_serve_costs, time_limit, log_path, discard_less_preferred)


def solve_LP_relaxation(
    problem: UFLPP,
    fixations: Fixations | None = None,
    local_open_costs: np.ndarray | None = None,
    local_serve_costs: np.ndarray | None = None,
    time_limit: float = float("inf"),
    log_path: str | None = None
) -> Solution:
    return solve(problem, ProblemType.LPR, fixations, local_open_costs,
                 local_serve_costs, time_limit, log_path)


def solve_favorite_LP_relaxation(
    problem: UFLPP,
    fixations: Fixations | None = None,
    time_limit: float = float("inf")
) -> Solution:
    """LP relaxation with only the rank-0 preference rows (x_{i,fav_i} >= y_{fav_i}),
    the LP whose dual the donation dual ascends, so its value is the ceiling of that bound
    """
    return solve(problem, ProblemType.LPR, fixations, time_limit=time_limit,
                 favorite_rows_only=True)


def apply_fixations(
    problem: UFLPP,
    x: gp.MVar,
    y: gp.MVar,
    fixations: Fixations | None,
    discard_less_preferred: bool = False
) -> None:
    """encodes the fixations as variable bounds: fixed-open --> y=1, fixed-closed --> y=0
    also resets x

    discard_less_preferred forbids assigning a customer to any facility
    they prefer less than a fixed-open facility
    redundant when the Wagner-Falkson constraints are given and not part of the plain UFLP
    only required for the UFLP relaxation in hp_bnb to respect the branching decisions
    """
    y.lb = np.where(fixations.is_open, 1.0, 0.0) if fixations else 0.0
    y.ub = np.where(fixations.is_closed, 0.0, 1.0) if fixations else 1.0
    x.lb = 0.0
    x.ub = 1.0

    if fixations is None or not discard_less_preferred:
        return

    is_open = np.asarray(fixations.is_open, dtype=bool)
    open_in_preferences = is_open[problem.preferences]
    has_open_facility = open_in_preferences.any(axis=1)
    first_open_rank = open_in_preferences.argmax(axis=1)
    ranks = np.arange(problem.n_facilities)[None, :]
    banned = has_open_facility[:, None] & (ranks > first_open_rank[:, None])
    banned_customers, banned_ranks = np.nonzero(banned)
    if banned_customers.size > 0:
        x[banned_customers, problem.preferences[banned_customers, banned_ranks]].ub = 0.0


def build_model(
    problem: UFLPP,
    problem_type: ProblemType,
    fixations: Fixations | None,
    open_costs: np.ndarray,
    serve_costs: np.ndarray,
    time_limit: float,
    discard_less_preferred: bool = False,
    # favorite_rows_only keeps only the rank-0 preference rows
    # this gives the LP whose dual DonationDual ascends
    favorite_rows_only: bool = False
) -> tuple[gp.Model, gp.MVar, gp.MVar]:
    model = gp.Model()
    model.setParam("Threads", 1)
    model.setParam("OutputFlag", 0)
    model.setParam("SoftMemLimit", 10.0)
    if time_limit != float("inf"):
        model.setParam("TimeLimit", time_limit)

    vtype = GRB.BINARY if problem_type.is_integral() else GRB.CONTINUOUS
    x = model.addMVar((problem.n_customers, problem.n_facilities), vtype=vtype, name="x")
    y = model.addMVar(problem.n_facilities, vtype=vtype, name="y")
    apply_fixations(problem, x, y, fixations, discard_less_preferred)

    model.addConstr(x.sum(axis=1) == 1, name="assignments")
    model.addConstr(x <= y[None, :], name="only_if_open")

    if favorite_rows_only:
        rows = np.arange(problem.n_customers)[:, None]
        x_by_rank = x[rows, problem.preferences]
        # the rank-0 preference row: x_{i,fav_i} >= y_{fav_i}
        model.addConstr(x_by_rank[:, 1:].sum(axis=1) + y[problem.preferences[:, 0]] <= 1,
                        name="favorite_preferences")
    elif problem_type.enforces_preferences():
        rows = np.arange(problem.n_customers)[:, None]
        x_by_rank = x[rows, problem.preferences]
        # lower triangle of an array
        less_preferred_facs = np.tril(np.ones((problem.n_facilities, problem.n_facilities)), k=-1)
        model.addConstr(x_by_rank @ less_preferred_facs + y[problem.preferences] <= 1,
                        name="preferences")

    model.setObjective(open_costs @ y + (serve_costs * x).sum(), GRB.MINIMIZE)
    return model, x, y


def solve(
    problem: UFLPP,
    problem_type: ProblemType,
    fixations: Fixations | None = None,
    local_open_costs: np.ndarray | None = None,
    local_serve_costs: np.ndarray | None = None,
    time_limit: float = float("inf"),
    log_path: str | None = None,
    discard_less_preferred: bool = False,
    favorite_rows_only: bool = False
) -> Solution:
    """local_open_costs and local_serve_costs are for cases where the costs change
    during the branch-and-bound (only used in hp_bnb)
    """
    open_costs = np.asarray(problem.open_costs if local_open_costs is None else local_open_costs,
                            dtype=np.float64)
    serve_costs = np.asarray(problem.serve_costs if local_serve_costs is None else local_serve_costs,
                             dtype=np.float64)

    start = time.perf_counter()
    model, x, y = build_model(problem, problem_type, fixations, open_costs, serve_costs,
                              time_limit, discard_less_preferred, favorite_rows_only)
    build_seconds = time.perf_counter() - start
    if time_limit != float("inf"):
        model.setParam("TimeLimit", max(0.0, time_limit - build_seconds))
    callback = BoundLogger(build_seconds, log_path) if log_path is not None else None
    model.optimize(callback)
    if callback is not None:
        callback.record_summary(model, time.perf_counter() - start)
        callback.write_as_json(log_path)

    solution = read_solution(model, x, y)
    model.dispose()
    return solution


def read_solution(model: gp.Model, x: gp.MVar, y: gp.MVar) -> Solution:
    # empty solution when nothing was found (infeasible or time limit hit)
    if model.SolCount == 0:
        return Solution([], [], float("inf"))
    openings = [int(facility) for facility in np.flatnonzero(y.X > 0.5)]
    assignments = [int(facility) for facility in x.X.argmax(axis=1)]
    return Solution(openings, assignments, model.ObjVal)


class ReusableUFLPRelaxation:
    """UFLP model that is built once and can be reused across bnb nodes"""
    def __init__(self, problem: UFLPP, discard_less_preferred: bool = False) -> None:
        self.problem = problem
        self.discard_less_preferred = discard_less_preferred
        self.model, self.x, self.y = build_model(
            problem, ProblemType.UFLP, None, problem.open_costs,
            problem.serve_costs, float("inf")
        )

    def solve(
        self,
        fixations: Fixations | None = None,
        local_open_costs: np.ndarray | None = None,
        local_serve_costs: np.ndarray | None = None,
        time_limit: float = float("inf")
    ) -> tuple[Solution, bool]:
        """returns the solution and whether it is optimal, which it is not if the time limit was hit"""
        open_costs = np.asarray(
            self.problem.open_costs if local_open_costs is None else local_open_costs,
            dtype=np.float64
        )
        serve_costs = np.asarray(
            self.problem.serve_costs if local_serve_costs is None else local_serve_costs,
            dtype=np.float64
        )
        if time_limit != float("inf"):
            self.model.setParam("TimeLimit", time_limit)

        # in hp_bnb only, local costs change as facilities close and require updates
        self.y.Obj = open_costs
        self.x.Obj = serve_costs
        apply_fixations(self.problem, self.x, self.y, fixations, self.discard_less_preferred)

        self.model.optimize()
        return read_solution(self.model, self.x, self.y), self.model.Status == GRB.OPTIMAL


def validate_solution(problem: UFLPP, provided_solution: Solution) -> tuple[bool, Solution]:
    gurobi_solution = solve_UFLPP(problem)
    return (isclose(gurobi_solution.value, provided_solution.value), gurobi_solution)


class BoundLogger:
    """logger to use as callback in gurobi
    also logs the final statistics
    with a checkpoint_path, the log so far is also written there every checkpoint_seconds
    so a run killed from outside (e.g. out of memory) still leaves a log
    """
    def __init__(
        self,
        build_seconds: float = 0.0,
        checkpoint_path: str | None = None,
        checkpoint_seconds: float = 30.0
    ) -> None:
        self.build_seconds = build_seconds
        self.checkpoint_path = checkpoint_path
        self.checkpoint_seconds = checkpoint_seconds
        self.next_checkpoint = time.perf_counter()
        self.lower_bounds = []
        self.upper_bounds = []
        self.summary = {}

    def record_summary(self, model: gp.Model, runtime: float) -> None:
        has_incumbent = model.SolCount > 0
        # MIPGap is only defined for MIP models
        gap = None
        if has_incumbent:
            gap = model.MIPGap if model.IsMIP == 1 else 0.0
        self.summary = {
            "status": model.Status,
            "solved": model.Status == GRB.OPTIMAL,
            "runtime": runtime,
            "gap": gap,
            "objective": model.ObjVal if has_incumbent else None,
            "bound": model.ObjBound,
            "nodes": int(model.NodeCount)
        }

    def __call__(self, model: gp.Model, where: int) -> None:
        # found a new MIP incumbent
        if where == GRB.Callback.MIPSOL:
            new_bound = model.cbGet(GRB.Callback.MIPSOL_OBJ)
            if not self.upper_bounds or new_bound < self.upper_bounds[-1]["value"]:
                self.upper_bounds.append({
                    "value": new_bound,
                    "time": self.build_seconds + model.cbGet(GRB.Callback.RUNTIME)
                })
        # currently in MIP
        elif where == GRB.Callback.MIP:
            current_bound = model.cbGet(GRB.Callback.MIP_OBJBND)
            if not self.lower_bounds or current_bound > self.lower_bounds[-1]["value"]:
                self.lower_bounds.append({
                    "value": current_bound,
                    "time": self.build_seconds + model.cbGet(GRB.Callback.RUNTIME)
                })

        # RUNTIME is not available while polling
        if (self.checkpoint_path is not None and where != GRB.Callback.POLLING
                and time.perf_counter() >= self.next_checkpoint):
            self.record_checkpoint_summary(model, where)
            self.write_as_json(self.checkpoint_path)
            self.next_checkpoint = time.perf_counter() + self.checkpoint_seconds

    def record_checkpoint_summary(self, model: gp.Model, where: int) -> None:
        """sets the summary of a solve that has not returned yet"""
        objective = self.upper_bounds[-1]["value"] if self.upper_bounds else None
        bound = self.lower_bounds[-1]["value"] if self.lower_bounds else None
        gap = None
        # same definition as gurobi's MIPGap
        if objective is not None and bound is not None and objective != 0.0:
            gap = abs(objective - bound) / abs(objective)
        nodes = self.summary.get("nodes")
        if where == GRB.Callback.MIP:
            nodes = int(model.cbGet(GRB.Callback.MIP_NODCNT))
        self.summary = {
            "status": None,
            "solved": False,
            "runtime": self.build_seconds + model.cbGet(GRB.Callback.RUNTIME),
            "gap": gap,
            "objective": objective,
            "bound": bound,
            "nodes": nodes
        }

    def write_as_json(self, file_path: str | None = None) -> None:
        if file_path is None:
            file_path = path.join(LOG_DIRECTORY, f"gurobi_log_{int(time.time())}.json")
        makedirs(path.dirname(file_path), exist_ok=True)
        data_to_write = {"summary": self.summary, "lower_bounds": self.lower_bounds,
                         "upper_bounds": self.upper_bounds}
        # written to a temporary file first, so a kill during the write keeps the previous log
        temporary_path = file_path + ".tmp"
        with open(temporary_path, "w") as file:
            json.dump(data_to_write, file, indent=2)
        replace(temporary_path, file_path)
