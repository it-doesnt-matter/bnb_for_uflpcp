import sys
import time
from os import makedirs, path

from core.mip_solver import ProblemType, solve_UFLP_relaxation, solve_UFLPP
from core.uflpp import UFLPP
from tuning.helper import RESULTS_DIRECTORY, TUNING_INSTANCES_DIRECTORY

TIME_LIMIT = 3600.0
INSTANCE_SIZES = [50, 100, 300, 500, 700, 1000]
SOLVERS = {ProblemType.UFLP: solve_UFLP_relaxation, ProblemType.UFLPP: solve_UFLPP}
LOG_DIRECTORY = path.join(RESULTS_DIRECTORY, "tuning", "gurobi_uflpp_vs_uflp")


def main() -> None:
    # expects exactly one argument, the index into INSTANCE_SIZES
    # every call solves only a single instance, so an OOM kill only loses that instance
    size_choices = [str(index) for index in range(len(INSTANCE_SIZES))]
    if len(sys.argv) != 2 or sys.argv[1] not in size_choices:
        size_legend = ", ".join(f"{index} = {size}" for index, size in enumerate(INSTANCE_SIZES))
        print(f"Please specify exactly one argument, the index of the instance size ({size_legend})!")
        sys.exit()

    makedirs(LOG_DIRECTORY, exist_ok=True)
    stamp = time.strftime("%m_%d_%H_%M")

    size = INSTANCE_SIZES[int(sys.argv[1])]
    file_path = path.join(TUNING_INSTANCES_DIRECTORY, f"u{size}x{size}_0.csv")
    problem = UFLPP.read_from_file(file_path)
    problem.compute_rank()
    problem.compute_base_forced_cost()

    for problem_type, solver in SOLVERS.items():
        log_path = path.join(LOG_DIRECTORY, f"{problem.name}_{problem_type.name}_{stamp}.json")
        solver(problem, time_limit=TIME_LIMIT, log_path=log_path)
        print(f"finished {problem.name} as {problem_type.name}")


if __name__ == "__main__":
    main()
