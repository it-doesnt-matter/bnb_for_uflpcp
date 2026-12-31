import csv
import time
from os import makedirs, path

from core.dd_bnb import DD_BnB_Tree
from core.uflpp import UFLPP
from tuning.helper import TUNING_INSTANCES_DIRECTORY, RESULTS_DIRECTORY, load_problems_from_folder

TIME_LIMIT = 600.0
VARIANTS = {"desc_favorite": 0, "asc_favorite": 1, "natural": 2, "breakpoints": 3}

LOG_DIRECTORY = path.join(RESULTS_DIRECTORY, "tuning", "dd_visit_order")
OUTPUT_STEM = "raw_log_dvo"
CSV_COLUMNS = ["instance", "n_facilities", "n_customers", "variant", "seconds", "nodes_popped",
               "nodes_evaluated", "solved", "objective_value", "final_lower_bound", "gap"]


def run_variant(problem: UFLPP, order_type: int) -> dict:
    tree = DD_BnB_Tree(problem, order_type=order_type, warm_start_enabled=True)
    start = time.perf_counter()
    solution = tree.solve(time_limit=TIME_LIMIT, verbose=False)
    elapsed = time.perf_counter() - start
    return {"seconds": elapsed, "nodes_popped": tree.node_counts["n_popped"],
            "nodes_evaluated": tree.node_counts["n_evaluated"], "solved": tree.solved,
            "objective_value": solution.value, "final_lower_bound": tree.lower_bound}


def get_gap(result: dict) -> float:
    """returns the remaining optimality gap, 0 if the optimality of the incumbent was proven"""
    objective_value = result["objective_value"]
    if objective_value == 0.0 or objective_value == float("inf"):
        return float("nan")
    if result["solved"]:
        return 0.0
    return max(objective_value - result["final_lower_bound"], 0.0) / abs(objective_value)


def main() -> None:
    makedirs(LOG_DIRECTORY, exist_ok=True)
    stamp = time.strftime("%m_%d_%H_%M")
    output_path = path.join(LOG_DIRECTORY, f"{OUTPUT_STEM}_{stamp}.csv")

    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)

        for problem in load_problems_from_folder(TUNING_INSTANCES_DIRECTORY):
            print(f"{problem.name} ({problem.n_facilities}x{problem.n_customers})")
            for variant, order_type in VARIANTS.items():
                result = run_variant(problem, order_type)
                gap = get_gap(result)
                writer.writerow([
                    problem.name, problem.n_facilities, problem.n_customers, variant,
                    f"{result['seconds']:.3f}", result["nodes_popped"], result["nodes_evaluated"],
                    int(result["solved"]), f"{result['objective_value']:.6f}",
                    f"{result['final_lower_bound']:.6f}", f"{gap:.8f}"
                ])
                file.flush()
                print(f"    finished {variant} order")


if __name__ == "__main__":
    main()
