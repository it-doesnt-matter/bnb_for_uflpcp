import csv
from collections import defaultdict
from os import path

import numpy as np

from tuning.helper import get_latest_raw_path, get_shifted_geometric_mean
from tuning.root_ub_heuristics_experiment import LOG_DIRECTORY, OUTPUT_STEM, TOLERANCE, VNS_BUDGETS


METHODS = [
    f"{start}{suffix}"
    for start in ["greedy", "stingy"]
    for suffix in ["", "_ls"] + [f"_vns_{budget}" for budget in VNS_BUDGETS]
]
GAP_SHIFT = 1.0
TIME_SHIFT = 10.0
# upper edges in percent of the gap classes that colour the heat table, see write_gap_matrix
GAP_BIN_EDGES = [0.1, 0.5, 1.0, 2.0, 5.0]

# Run = the raw log row of one (instance, method) pair
# key          value
# best         smallest solution value over the seeds (= mean = worst for deterministic methods)
# mean         mean solution value over the seeds
# worst        largest solution value over the seeds
# time         wall time per run in seconds, including the shared starting point
# shakes       mean number of shakes per run, 0 for the methods without shaking
Run = dict[str, float]
# Runs[instance][method] = Run
Runs = dict[str, dict[str, Run]]
# Instance = the columns of the raw log that describe the instance, not the method
# key                value
# n_facilities       number of facilities
# n_customers        number of customers
# reference          Gurobi value after at most 600 s, nan for the sizes without a reference
# reference_proven   1 if Gurobi proved optimality, 0 otherwise
Instance = dict[str, float | int | bool]
# Instances[instance] = Instance
Instances = dict[str, Instance]


def read_log(file_path: str) -> tuple[Runs, Instances]:
    runs = defaultdict(dict)
    instances = {}
    with open(file_path, newline="") as file:
        for row in csv.DictReader(file):
            instance = row["instance"]
            instances[instance] = {
                "n_facilities": int(row["n_facilities"]),
                "n_customers": int(row["n_customers"]),
                "reference": float(row["reference"]),
                "reference_proven": row["reference_proven"] == "True"
            }
            runs[instance][row["method"]] = {
                "best": float(row["best"]),
                "mean": float(row["mean"]),
                "worst": float(row["worst"]),
                "time": float(row["time"]),
                "shakes": float(row["shakes"])
            }
    return runs, instances


def sort_instances_by_size(instances: Instances) -> list[str]:
    return sorted(instances, key=lambda name: (
        instances[name]["n_facilities"] * instances[name]["n_customers"],
        instances[name]["n_facilities"], name
    ))


def get_best_value_found(runs: Runs, instances: Instances, instance: str) -> float:
    values = [runs[instance][method]["best"] for method in METHODS]
    if np.isfinite(instances[instance]["reference"]):
        values.append(instances[instance]["reference"])
    return min(values)


def get_gap(value: float, best_known: float) -> float:
    """returns percentage by which value exceeds best_known, exactly 0 within TOLERANCE"""
    gap = (value - best_known) / abs(best_known)
    return 0.0 if abs(gap) < TOLERANCE else 100.0 * gap


def get_label(instances: Instances, instance: str) -> str:
    """returns tick label of the instance: 50x200-1 for u50x200_1"""
    n, m = instances[instance]["n_facilities"], instances[instance]["n_customers"]
    return f"{n}x{m}-{instance.rsplit('_', 1)[1]}"


def get_method_label(method: str) -> str:
    """returns point label of the method: greedy, +LS or the VNS budget"""
    if method.endswith("_ls"):
        return "+LS"
    if "_vns_" in method:
        return method.rsplit("_", 1)[1]
    return method


def get_gap_bin(gap: float) -> int:
    """returns colour class of a gap in the heat table: 1 for gap 0, then 2 + the number of
    GAP_BIN_EDGES below the gap, so 2 for (0, 0.1] up to 7 for above 5 percent
    """
    if gap == 0.0:
        return 1
    return 2 + sum(gap > edge for edge in GAP_BIN_EDGES)


def write_gap_by_instance(file_path: str, runs: Runs, instances: Instances, order: list[str]) -> None:
    """writes one row per instance, sorted by problem size
    index                position of the instance in the sorted order, starting at 1
    instance             instance name
    label                tick label, e.g. 50x200-1
    n_facilities         number of facilities
    n_customers          number of customers
    best_known           smallest value any method or the reference found on the instance
    reference_gap        gap of the Gurobi reference to best_known in percent
                         nan for the instances without a reference
    reference_proven     1 if Gurobi proved optimality, 0 otherwise
    {method}_gap_best    gap of the best run to best_known in percent
    {method}_gap_mean    gap of the mean value over the runs
    {method}_gap_worst   gap of the worst run
    {method}_err_minus   gap_mean - gap_best, the lower error bar of the mean
    {method}_err_plus    gap_worst - gap_mean, the upper error bar of the mean
    {method}_time        wall time per run in seconds
    {method}_shakes      mean number of shakes per run
    """
    header = ["index", "instance", "label", "n_facilities", "n_customers", "best_known",
              "reference_gap", "reference_proven"]
    for method in METHODS:
        header += [f"{method}_{column}" for column in
                   ["gap_best", "gap_mean", "gap_worst", "err_minus", "err_plus", "time", "shakes"]]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for index, instance in enumerate(order, start=1):
            best_known = get_best_value_found(runs, instances, instance)
            reference = instances[instance]["reference"]
            reference_gap = get_gap(reference, best_known) if np.isfinite(reference) else float("nan")
            row = [index, instance, get_label(instances, instance),
                   instances[instance]["n_facilities"], instances[instance]["n_customers"],
                   f"{best_known:.6f}", f"{reference_gap:.4f}",
                   int(instances[instance]["reference_proven"])]
            for method in METHODS:
                run = runs[instance][method]
                gap_best = get_gap(run["best"], best_known)
                gap_mean = get_gap(run["mean"], best_known)
                gap_worst = get_gap(run["worst"], best_known)
                row += [f"{gap_best:.4f}", f"{gap_mean:.4f}", f"{gap_worst:.4f}",
                        f"{gap_mean - gap_best:.4f}", f"{gap_worst - gap_mean:.4f}",
                        f"{run['time']:.4f}", f"{run['shakes']:.1f}"]
            writer.writerow(row)


def write_summary_by_method(
    file_path: str, runs: Runs, instances: Instances, order: list[str]
) -> None:
    """writes one row per method with the columns
    method               one of METHODS
    label                point label, see get_method_label
    best_known_hits      number of instances on which the best run reached best_known
    all_runs_hits        number of instances on which every run reached best_known
    proven_hits          number of instances with a proven reference on which the best run reached it
    reference_beaten     number of instances with a reference on which the best run is strictly below
                         the reference
    sgm_gap              shifted geometric mean (GAP_SHIFT) over the instances of the gap of the
                         mean value (percent)
    sgm_gap_best         the same for the gap of the best run
    sgm_gap_worst        the same for the gap of the worst run
    max_gap              largest gap of any run on any instance
    mean_rank            on every instance the methods are sorted by the gap of the mean value
                         ties share the smallest rank, the mean of those ranks
    sgm_time             shifted geometric mean (TIME_SHIFT) over the instances of the wall time
                         per run in seconds
    min_time             smallest wall time per run over the instances in seconds
    max_time             largest wall time per run over the instances in seconds
    mean_shakes          mean over the instances of the shakes per run
    """
    header = ["method", "label", "best_known_hits", "all_runs_hits", "proven_hits",
              "reference_beaten", "sgm_gap", "sgm_gap_best", "sgm_gap_worst", "max_gap",
              "mean_rank", "sgm_time", "min_time", "max_time", "mean_shakes"]

    gap_bests = {method: [] for method in METHODS}
    gap_means = {method: [] for method in METHODS}
    gap_worsts = {method: [] for method in METHODS}
    ranks = {method: [] for method in METHODS}
    counts = {method: defaultdict(int) for method in METHODS}
    for instance in order:
        best_known = get_best_value_found(runs, instances, instance)
        reference = instances[instance]["reference"]
        for method in METHODS:
            run = runs[instance][method]
            gap_bests[method].append(get_gap(run["best"], best_known))
            gap_means[method].append(get_gap(run["mean"], best_known))
            gap_worsts[method].append(get_gap(run["worst"], best_known))
            if get_gap(run["best"], best_known) == 0.0:
                counts[method]["best_known_hits"] += 1
                if instances[instance]["reference_proven"]:
                    counts[method]["proven_hits"] += 1
            if get_gap(run["worst"], best_known) == 0.0:
                counts[method]["all_runs_hits"] += 1
            if np.isfinite(reference) and get_gap(run["best"], reference) < 0.0:
                counts[method]["reference_beaten"] += 1
        # rank 1 for the smallest gap of the mean value, equal gaps share the smallest rank
        instance_gaps = [gap_means[method][-1] for method in METHODS]
        for method, gap in zip(METHODS, instance_gaps):
            ranks[method].append(1 + sum(other < gap for other in instance_gaps))

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for method in METHODS:
            times = [runs[instance][method]["time"] for instance in order]
            shakes = [runs[instance][method]["shakes"] for instance in order]
            writer.writerow([
                method, get_method_label(method), counts[method]["best_known_hits"],
                counts[method]["all_runs_hits"], counts[method]["proven_hits"],
                counts[method]["reference_beaten"],
                f"{get_shifted_geometric_mean(gap_means[method], GAP_SHIFT):.4f}",
                f"{get_shifted_geometric_mean(gap_bests[method], GAP_SHIFT):.4f}",
                f"{get_shifted_geometric_mean(gap_worsts[method], GAP_SHIFT):.4f}",
                f"{max(gap_worsts[method]):.4f}", f"{np.mean(ranks[method]):.4f}",
                f"{get_shifted_geometric_mean(times, TIME_SHIFT):.4f}", f"{min(times):.4f}",
                f"{max(times):.4f}", f"{np.mean(shakes):.1f}"
            ])


def write_time_by_size(file_path: str, runs: Runs, instances: Instances, order: list[str]) -> None:
    """writes one row per instance size, sorted by problem size
        size                 n_facilities x n_customers, e.g. 50x200
        n_facilities         number of facilities
        n_customers          number of customers
        {method}_min_time    smallest wall time per run over the instances of that size in seconds
        {method}_max_time    largest wall time per run over the instances of that size in seconds
    """
    sizes = defaultdict(list)
    for instance in order:
        sizes[instances[instance]["n_facilities"], instances[instance]["n_customers"]].append(instance)

    header = ["size", "n_facilities", "n_customers"]
    for method in METHODS:
        header += [f"{method}_min_time", f"{method}_max_time"]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for (n, m), names in sizes.items():
            row = [f"{n}x{m}", n, m]
            for method in METHODS:
                times = [runs[instance][method]["time"] for instance in names]
                row += [f"{min(times):.4f}", f"{max(times):.4f}"]
            writer.writerow(row)


def write_gap_matrix(file_path: str, runs: Runs, instances: Instances, order: list[str]) -> None:
    """writes one row per cell of the heat table, column varying fastest
        column    position of the method in METHODS starting at 1, len(METHODS) + 1 for the reference
        row       position of the instance in order starting at 1
        gap       gap of the mean value (of the reference) in percent, nan for the instances without
                a reference
        bin       colour class of the cell, see get_gap_bin, 0 for the instances without a reference
    """
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["column", "row", "gap", "bin"])
        for row, instance in enumerate(order, start=1):
            best_known = get_best_value_found(runs, instances, instance)
            gaps = [get_gap(runs[instance][method]["mean"], best_known) for method in METHODS]
            reference = instances[instance]["reference"]
            gaps.append(get_gap(reference, best_known) if np.isfinite(reference) else float("nan"))
            for column, gap in enumerate(gaps, start=1):
                writer.writerow([column, row, f"{gap:.4f}",
                                 get_gap_bin(gap) if np.isfinite(gap) else 0])


def main() -> None:
    runs, instances = read_log(get_latest_raw_path(LOG_DIRECTORY, OUTPUT_STEM))
    order = sort_instances_by_size(instances)
    write_gap_by_instance(path.join(LOG_DIRECTORY, "gap_by_instance.csv"), runs, instances, order)
    write_summary_by_method(path.join(LOG_DIRECTORY, "summary_by_method.csv"),
                            runs, instances, order)
    write_time_by_size(path.join(LOG_DIRECTORY, "time_by_size.csv"), runs, instances, order)
    write_gap_matrix(path.join(LOG_DIRECTORY, "gap_matrix.csv"), runs, instances, order)
    print("Success!")


if __name__ == "__main__":
    main()
