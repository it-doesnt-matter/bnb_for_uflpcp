import csv
import glob
import json
from os import path

from core.uflpp import UFLPP
from study.computational_study import (INSTANCES_DIRECTORY, LOG_DIRECTORY, SOLVERS, TIME_LIMIT,
                                       get_relative_instance_stems)
from tuning.gurobi_uflpp_vs_uflp_summarizer import get_gap
from tuning.helper import get_shifted_geometric_mean

ALGORITHMS = list(SOLVERS)
AVELLA_SIZES = [300, 500, 700, 1000]
AVELLA_SETS = [f"avella_boccia/data_set_{size}" for size in AVELLA_SIZES]
HANJOUL_PEETERS_SETS = [f"hanjoul_peeters/group_{group}" for group in (1, 2, 3)]
INSTANCE_SETS = AVELLA_SETS + HANJOUL_PEETERS_SETS
GUROBI_SETS_WITHOUT_LOGS = ["avella_boccia/data_set_700", "avella_boccia/data_set_1000"]
STAMP_PATTERN = "_".join(["[0-9][0-9]"] * 4)
# shifts of the shifted geometric mean
GAP_SHIFT = 1.0
NODE_SHIFT = 100.0
INTEGRAL_SHIFT = 0.01 * TIME_LIMIT

# (time in seconds, value) of every improvement of a bound
Bounds = list[tuple[float, float]]
# Log = what we need from the json log of a run, the same for all algorithms
# key              value
# solved           optimality was proven within the time limit
# runtime          in seconds, None if the run ran out of memory
# nodes            number of BnB nodes for which the lower bound was computed
#                  None if the run ran out of memory
# peak_memory      in MiB, None for gurobi
# primal_bounds    Bounds
# dual_bounds      Bounds
Log = dict[str, float | int | bool | None | Bounds]
# Run = one row of runs.csv, see write_runs()
Run = dict[str, str | float | int | bool | None]

RUN_COLUMNS = ["instance_set", "instance", "algorithm", "solved", "runtime", "nodes",
               "primal_bound", "dual_bound", "root_gap", "final_gap", "primal_gap",
               "primal_integral", "dual_integral", "primal_dual_integral", "peak_memory"]


def get_log_path(algorithm: str, instance: str) -> str | None:
    """returns None if the run left no log, which is only accepted for GUROBI_SETS_WITHOUT_LOGS"""
    stem = glob.escape(path.join(LOG_DIRECTORY, algorithm, instance))
    matches = glob.glob(f"{stem}_{STAMP_PATTERN}.json")
    if len(matches) == 1:
        return matches[0]
    if not matches and algorithm == "gurobi" and path.dirname(instance) in GUROBI_SETS_WITHOUT_LOGS:
        return None
    raise FileNotFoundError(f"Expected one log of {algorithm} on {instance}, found {len(matches)}!")


def read_log(algorithm: str, instance: str) -> Log:
    log_path = get_log_path(algorithm, instance)
    if log_path is None:
        return {"solved": False, "runtime": None, "nodes": None, "peak_memory": None,
                "primal_bounds": [], "dual_bounds": []}
    with open(log_path) as file:
        data = json.load(file)

    if algorithm == "gurobi":
        summary, bounds = data["summary"], data
        log = {
            "solved": summary["solved"],
            # status None = the run was killed, its summary only stems from the last checkpoint
            "runtime": None if summary["status"] is None else summary["runtime"],
            "nodes": summary["nodes"],
            "peak_memory": None
        }
    else:
        bounds = data["bounds"]
        log = {
            "solved": data["solved"],
            "runtime": sum(data["times"].values()),
            "nodes": data["node counts"]["n_evaluated"],
            "peak_memory": data["peak memory (MiB)"]
        }
    log["primal_bounds"] = [(entry["time"], entry["value"]) for entry in bounds["upper_bounds"]]
    log["dual_bounds"] = [(entry["time"], entry["value"]) for entry in bounds["lower_bounds"]]

    # gurobi's final bounds can be better than the last ones its callback has seen
    if algorithm == "gurobi" and summary["objective"] is not None:
        log["primal_bounds"].append((summary["runtime"], summary["objective"]))
    if algorithm == "gurobi" and summary["bound"] is not None:
        log["dual_bounds"].append((summary["runtime"], summary["bound"]))
    return log


def get_best_bounds(log: Log) -> tuple[float | None, float | None]:
    """returns the best primal and dual bound of a run or None if it has found none"""
    primal_bound = min((value for _, value in log["primal_bounds"]), default=None)
    if log["solved"]:
        return primal_bound, primal_bound
    return primal_bound, max((value for _, value in log["dual_bounds"]), default=None)


def get_references(logs: dict[str, Log]) -> tuple[float, float]:
    """returns the best primal and dual bound that any algorithm has found on an instance"""
    best_bounds = [get_best_bounds(log) for log in logs.values()]
    primal_reference = min(primal for primal, _ in best_bounds if primal is not None)
    if any(log["solved"] for log in logs.values()):
        return primal_reference, primal_reference
    return primal_reference, max(dual for _, dual in best_bounds if dual is not None)


def compute_gap_integral(primal_bounds: Bounds, dual_bounds: Bounds, end: float) -> float:
    changes = [(time, "primal", value) for time, value in primal_bounds]
    changes += [(time, "dual", value) for time, value in dual_bounds]
    changes.sort(key=lambda change: change[0])

    integral, last_time = 0.0, 0.0
    primal_bound, dual_bound = None, None
    for time, kind, value in changes:
        time = min(time, end)
        integral += get_gap(primal_bound, dual_bound) * (time - last_time)
        last_time = time
        if kind == "primal":
            primal_bound = value if primal_bound is None else min(primal_bound, value)
        else:
            dual_bound = value if dual_bound is None else max(dual_bound, value)
    return integral + get_gap(primal_bound, dual_bound) * (end - last_time)


def summarize_run(algorithm: str, instance: str, log: Log, references: tuple[float, float]) -> Run:
    primal_bound, dual_bound = get_best_bounds(log)
    primal_reference, dual_reference = references
    primal_bounds = log["primal_bounds"]
    dual_bounds = log["dual_bounds"]
    # all gaps of a solved run are 0 from its runtime on
    end = min(log["runtime"], TIME_LIMIT) if log["solved"] else TIME_LIMIT

    # our solvers log their first bounds after the root node
    if algorithm != "gurobi":
        root_gap = 100.0 * get_gap(primal_bounds[0][1], dual_bounds[0][1])
    # gurobi's first lower bound is always 0, so its root gap is unknown
    else:
        root_gap = None

    return {
        "instance_set": path.dirname(instance),
        "instance": path.basename(instance),
        "algorithm": algorithm,
        "solved": log["solved"],
        "runtime": log["runtime"],
        "nodes": log["nodes"],
        "primal_bound": primal_bound,
        "dual_bound": dual_bound,
        "root_gap": root_gap,
        "final_gap": 100.0 * get_gap(primal_bound, dual_bound),
        "primal_gap": 100.0 * get_gap(primal_bound, primal_reference),
        "primal_integral": compute_gap_integral(primal_bounds, [(0.0, primal_reference)], end),
        "dual_integral": compute_gap_integral([(0.0, dual_reference)], dual_bounds, end),
        "primal_dual_integral": compute_gap_integral(primal_bounds, dual_bounds, end),
        "peak_memory": log["peak_memory"]
    }


def get_runs() -> list[Run]:
    runs = []
    for instance_set in INSTANCE_SETS:
        for instance in get_relative_instance_stems([instance_set]):
            logs = {algorithm: read_log(algorithm, instance) for algorithm in ALGORITHMS}
            references = get_references(logs)
            runs += [summarize_run(algorithm, instance, logs[algorithm], references)
                     for algorithm in ALGORITHMS]
    return runs


def format_value(value: str | float | int | bool | None) -> str | int:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    return f"{value:.4f}" if isinstance(value, float) else value


def write_runs(file_path: str, runs: list[Run]) -> None:
    """writes one row per run, a value that does not exist is left empty
        solved                  1 if optimality was proven within the time limit
        runtime                 in seconds
        nodes                   number of evaluated nodes
        primal_bound            value of the best solution of the run
        dual_bound              best dual bound of the run
        root_gap                gap between the two bounds after the root node (%)
        final_gap               gap between the two bounds at the end (%)
        primal_gap              gap between primal_bound and the best known solution (%)
        primal_integral         in seconds
        dual_integral           in seconds
        primal_dual_integral    in seconds
        peak_memory             in MiB
    """
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(RUN_COLUMNS)
        for run in runs:
            writer.writerow([format_value(run[column]) for column in RUN_COLUMNS])


def get_average(runs: list[Run], column: str, shift: float) -> float | None:
    """shifted geometric mean of the column, None if a run has no value"""
    values = [run[column] for run in runs]
    return None if None in values else get_shifted_geometric_mean(values, shift)


def write_summary(file_path: str, runs: list[Run]) -> None:
    """writes one row per instance set and algorithm, a value that does not exist is left empty
    sgm = shifted geometric mean over the instances of the set
    """
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["instance_set", "algorithm", "instance_count", "solved_count",
                         "sgm_root_gap", "sgm_final_gap", "sgm_primal_gap",
                         "sgm_primal_dual_integral", "sgm_nodes", "max_peak_memory"])
        for instance_set in INSTANCE_SETS:
            for algorithm in ALGORITHMS:
                set_runs = [run for run in runs if run["instance_set"] == instance_set
                            and run["algorithm"] == algorithm]
                peak_memories = [run["peak_memory"] for run in set_runs]
                row = [
                    instance_set, algorithm, len(set_runs), sum(run["solved"] for run in set_runs),
                    get_average(set_runs, "root_gap", GAP_SHIFT),
                    get_average(set_runs, "final_gap", GAP_SHIFT),
                    get_average(set_runs, "primal_gap", GAP_SHIFT),
                    get_average(set_runs, "primal_dual_integral", INTEGRAL_SHIFT),
                    get_average(set_runs, "nodes", NODE_SHIFT),
                    None if None in peak_memories else max(peak_memories)
                ]
                writer.writerow([format_value(value) for value in row])


def write_avella_table(file_path: str, runs: list[Run], instance_set: str) -> None:
    """writes one row per instance of an Avella set, sorted by the number of the instance"""
    set_runs = {(run["instance"], run["algorithm"]): run for run in runs
                if run["instance_set"] == instance_set}
    # the names of the instances are i{size}_{number}
    instances = sorted({instance for instance, _ in set_runs},
                       key=lambda instance: int(instance.split("_")[1]))
    # an algorithm that has found no bounds on the whole set gets no columns
    algorithms = [algorithm for algorithm in ALGORITHMS
                  if any(set_runs[instance, algorithm]["primal_bound"] is not None
                         or set_runs[instance, algorithm]["dual_bound"] is not None
                         for instance in instances)]
    columns = ["primal_bound", "dual_bound", "final_gap"]
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["instance"] + [f"{algorithm}_{column}" for algorithm in algorithms
                                        for column in columns])
        for instance in instances:
            writer.writerow([instance] + [format_value(set_runs[instance, algorithm][column])
                                          for algorithm in algorithms for column in columns])


def get_generator_parameters(instance: str) -> list[float]:
    """returns the numbers in the name of a Hanjoul-Peeters instance, None counts as infinity"""
    return [float("inf") if part == "None" else float(part) for part in instance.split("_")]


def write_hanjoul_peeters_table(file_path: str, runs: list[Run]) -> None:
    """writes one row per Hanjoul-Peeters instance, all of them are solved by every algorithm"""
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["group", "instance", "n_facilities", "n_customers", "optimum"]
                        + [f"{algorithm}_{column}" for algorithm in ALGORITHMS
                           for column in ["runtime", "nodes"]])
        for group, instance_set in enumerate(HANJOUL_PEETERS_SETS, start=1):
            set_runs = {(run["instance"], run["algorithm"]): run for run in runs
                        if run["instance_set"] == instance_set}
            for instance in sorted({name for name, _ in set_runs}, key=get_generator_parameters):
                instance_runs = [set_runs[instance, algorithm] for algorithm in ALGORITHMS]
                if not all(run["solved"] for run in instance_runs):
                    raise ValueError(f"{instance_set}/{instance} is not solved by every algorithm")
                problem = UFLPP.read_from_file(
                    path.join(INSTANCES_DIRECTORY, instance_set, f"{instance}.csv"))
                row = [group, instance, problem.n_facilities, problem.n_customers,
                       min(run["primal_bound"] for run in instance_runs)]
                for run in instance_runs:
                    row += [run["runtime"], run["nodes"]]
                writer.writerow([format_value(value) for value in row])


def write_integral_distribution(file_path: str, runs: list[Run], column: str) -> None:
    """writes the curves of one panel of the figure, as steps for pgfplots' const plot
        share          percentage of the Avella instances
        {algorithm}    smallest x such that the integral is at most x on this share of the instances
    every curve starts at the smallest integral instead of 0, which a logarithmic axis cannot show
    """
    integrals = {
        algorithm: sorted(run[column] for run in runs if run["algorithm"] == algorithm
                          and run["instance_set"] in AVELLA_SETS)
        for algorithm in ALGORITHMS
    }
    instance_count = len(integrals[ALGORITHMS[0]])
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["share"] + ALGORITHMS)
        writer.writerow([format_value(0.0)]
                        + [format_value(integrals[algorithm][0]) for algorithm in ALGORITHMS])
        for index in range(instance_count):
            writer.writerow([format_value(100.0 * (index + 1) / instance_count)]
                            + [format_value(integrals[algorithm][index])
                               for algorithm in ALGORITHMS])
        writer.writerow([format_value(100.0)] + [format_value(TIME_LIMIT)] * len(ALGORITHMS))


def main() -> None:
    runs = get_runs()
    write_runs(path.join(LOG_DIRECTORY, "runs.csv"), runs)
    write_summary(path.join(LOG_DIRECTORY, "summary.csv"), runs)
    for size, instance_set in zip(AVELLA_SIZES, AVELLA_SETS):
        write_avella_table(path.join(LOG_DIRECTORY, f"avella_{size}_by_instance.csv"),
                           runs, instance_set)
    write_hanjoul_peeters_table(path.join(LOG_DIRECTORY, "hanjoul_peeters_by_instance.csv"), runs)
    for kind in ["primal", "dual", "primal_dual"]:
        write_integral_distribution(path.join(LOG_DIRECTORY, f"integral_distribution_{kind}.csv"),
                                    runs, f"{kind}_integral")
    print("Success!")


if __name__ == "__main__":
    main()
