import time
from math import isclose
from os import path

from core.dd_bnb import DD_BnB_Tree
from core.lr_bnb import LR_BnB_Tree
from core.mip_solver import solve_UFLPP
from core.uflpp import UFLPP, Solution

# any .csv file in instances/ (except original_data/) works here
INSTANCE_PATH = path.join(path.dirname(__file__), "..", "instances", "or_library", "cap131.csv")
# in seconds, per solver
TIME_LIMIT = 60.0


def print_result(solver_name: str, solution: Solution, seconds: float) -> None:
    print(f"\n{solver_name}")
    print(f"  objective value:  {solution.value:_.3f}")
    print(f"  open facilities:  {solution.openings}")
    print(f"  time:             {seconds:.2f} s")


def print_tree_statistics(tree: LR_BnB_Tree | DD_BnB_Tree) -> None:
    print(f"  solved:           {tree.solved}")
    print(f"  evaluated nodes:  {tree.node_counts['n_evaluated']}")


def main() -> None:
    # 1. load an instance
    problem = UFLPP.read_from_file(INSTANCE_PATH)
    print(f"{problem.name}: {problem.n_facilities} facilities, {problem.n_customers} customers")

    # both BnBs use the parameters of the computational study (study/computational_study.py)
    # solve() also writes a json log with the bounds over time, by default into logs/
    # verbose=True prints the bounds at every iteration

    # 2. BnB with the bound of the Lagrangian relaxation (core/combinatorial_LR.py)
    lr_tree = LR_BnB_Tree(problem)
    start = time.perf_counter()
    lr_solution = lr_tree.solve(
        time_limit=TIME_LIMIT,
        root_max_iterations=1000,
        child_max_iterations=200,
        multiplier_initialization_type=1,  # each customer's lowest serve cost
        eta_rel=0,  # pure pseudocost branching
        verbose=False,
        child_local_search_enabled=False
    )
    print_result("LR_BnB_Tree", lr_solution, time.perf_counter() - start)
    print_tree_statistics(lr_tree)

    # 3. BnB with the bound of the donation dual ascent (core/donation_dual.py)
    dd_tree = DD_BnB_Tree(
        problem,
        warm_start_enabled=True,  # a child node starts from the dual solution of its parent
        order_type=2  # visits the customers in ascending index order
    )
    start = time.perf_counter()
    dd_solution = dd_tree.solve(
        time_limit=TIME_LIMIT,
        verbose=False,
        child_local_search_enabled=False
    )
    print_result("DD_BnB_Tree", dd_solution, time.perf_counter() - start)
    print_tree_statistics(dd_tree)

    # 4. gurobi as the baseline
    start = time.perf_counter()
    gurobi_solution = solve_UFLPP(problem, time_limit=TIME_LIMIT)
    print_result("gurobi", gurobi_solution, time.perf_counter() - start)

    # 5. compare the objective values
    # they can differ if a solver hits TIME_LIMIT before it proves optimality
    print()
    for solver_name, solution in (("LR_BnB_Tree", lr_solution), ("DD_BnB_Tree", dd_solution)):
        is_equal = isclose(solution.value, gurobi_solution.value, rel_tol=1e-6)
        print(f"{solver_name} and gurobi have the same objective value: {is_equal}")


if __name__ == "__main__":
    main()
