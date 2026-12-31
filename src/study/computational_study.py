import sys
import time
import traceback
from os import listdir, makedirs, path
from typing import Callable

from core.dd_bnb import DD_BnB_Tree
from core.hp_bnb import HP_BnB_Tree
from core.lr_bnb import LR_BnB_Tree
from core.mip_solver import solve_UFLPP
from core.uflpp import UFLPP, Solution
from tuning.helper import MULTIPLIER_SEEDS, RESULTS_DIRECTORY, ROOT_DIRECTORY

INSTANCES_DIRECTORY = path.join(ROOT_DIRECTORY, "instances")
LOG_DIRECTORY = path.join(RESULTS_DIRECTORY, "study")
INSTANCE_SETS = [
    ["avella_boccia/data_set_300"],
    ["avella_boccia/data_set_500"],
    ["avella_boccia/data_set_700"],
    ["avella_boccia/data_set_1000"],
    ["or_library", "hanjoul_peeters/group_1", "hanjoul_peeters/group_2", "hanjoul_peeters/group_3"]
]

TIME_LIMIT = 3600.0
# no primal heuristic at the child nodes of lr_bnb and dd_bnb
CHILD_LOCAL_SEARCH_ENABLED = False
# LR_BnB_Tree.solve() keywords
LR_ROOT_MAX_ITERATIONS = 1000
LR_CHILD_MAX_ITERATIONS = 200
LR_MULTIPLIER_SEED = MULTIPLIER_SEEDS["min_c"]
# pure pseudocost branching
LR_ETA_REL = 0
# DD_BnB_Tree constructor keywords
DD_WARM_START_ENABLED = True
DD_ORDER_TYPE = 2

# runs one solver on a problem under a time limit and writes the solver's json log to log_path
Solver = Callable[[UFLPP, float, str], Solution]


def run_gurobi(problem: UFLPP, time_limit: float, log_path: str) -> Solution:
    return solve_UFLPP(problem, time_limit=time_limit, log_path=log_path)


def run_lr_bnb(problem: UFLPP, time_limit: float, log_path: str) -> Solution:
    tree = LR_BnB_Tree(problem)
    return tree.solve(
        time_limit=time_limit,
        root_max_iterations=LR_ROOT_MAX_ITERATIONS,
        child_max_iterations=LR_CHILD_MAX_ITERATIONS,
        multiplier_initialization_type=LR_MULTIPLIER_SEED,
        eta_rel=LR_ETA_REL,
        verbose=False,
        log_path=log_path,
        child_local_search_enabled=CHILD_LOCAL_SEARCH_ENABLED
    )


def run_dd_bnb(problem: UFLPP, time_limit: float, log_path: str) -> Solution:
    tree = DD_BnB_Tree(problem, warm_start_enabled=DD_WARM_START_ENABLED, order_type=DD_ORDER_TYPE)
    return tree.solve(time_limit=time_limit, verbose=False, log_path=log_path,
                      child_local_search_enabled=CHILD_LOCAL_SEARCH_ENABLED)


def run_hp_bnb(problem: UFLPP, time_limit: float, log_path: str) -> Solution:
    # HP_BnB_Tree.solve() mutates open_costs and serve_costs of its problem, so we pass a copy
    tree = HP_BnB_Tree(problem.copy())
    return tree.solve(time_limit=time_limit, verbose=False, log_path=log_path)


SOLVERS: dict[str, Solver] = {
    "gurobi": run_gurobi,
    "hp_bnb": run_hp_bnb,
    "lr_bnb": run_lr_bnb,
    "dd_bnb": run_dd_bnb
}


def get_relative_instance_stems(set_directories: list[str]) -> list[str]:
    file_paths = [path.join(INSTANCES_DIRECTORY, set_directory, file_name)
                  for set_directory in set_directories
                  for file_name in listdir(path.join(INSTANCES_DIRECTORY, set_directory))
                  if file_name.endswith(".csv")]
    file_paths.sort(key=lambda file_path: (path.getsize(file_path), file_path))
    return [path.splitext(path.relpath(file_path, INSTANCES_DIRECTORY))[0]
            for file_path in file_paths]


def run_instance(solver: str, set_index: int, instance_index: int) -> None:
    """instance_index refers to the order of get_relative_instance_stems()"""
    stamp = time.strftime("%m_%d_%H_%M")
    instance = get_relative_instance_stems(INSTANCE_SETS[set_index])[instance_index]
    instance_path = path.join(INSTANCES_DIRECTORY, f"{instance}.csv")
    problem = UFLPP.read_from_file(instance_path)
    print(f"starting {instance} ({problem.n_facilities}x{problem.n_customers})")

    log_path = path.join(LOG_DIRECTORY, solver, f"{instance}_{stamp}.json")
    makedirs(path.dirname(log_path), exist_ok=True)
    solution = SOLVERS[solver](problem, TIME_LIMIT, log_path)


def main() -> None:
    # expects exactly three arguments
    # the first to specify the solver (0 gurobi, 1 hp_bnb, 2 lr_bnb, 3 dd_bnb)
    # the second as index into INSTANCE_SETS (0-4)
    # the third as index of the instance within that set
    # every call solves only a single instance, this is needed to capture the peak memory
    solver_names = list(SOLVERS)
    solver_choices = [str(index) for index in range(len(solver_names))]
    set_choices = [str(index) for index in range(len(INSTANCE_SETS))]
    if (len(sys.argv) != 4 or sys.argv[1] not in solver_choices or sys.argv[2] not in set_choices):
        solver_legend = ", ".join(f"{index} = {name}" for index, name in enumerate(solver_names))
        print(f"Specify exactly three arguments: the solver ({solver_legend}), "
              f"the instance set out of ({', '.join(set_choices)}) "
              f"and the index of the instance within that set!")
        sys.exit()

    n_instances = len(get_relative_instance_stems(INSTANCE_SETS[int(sys.argv[2])]))
    if sys.argv[3] not in [str(index) for index in range(n_instances)]:
        print(f"The instance index must be out of (0-{n_instances - 1}) for this set!")
        sys.exit()

    run_instance(solver_names[int(sys.argv[1])], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
