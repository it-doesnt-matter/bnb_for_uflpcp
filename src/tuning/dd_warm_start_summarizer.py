import csv
from collections import defaultdict
from os import path

import numpy as np

from tuning.dd_warm_start_experiment import LOG_DIRECTORY, OUTPUT_STEM, VARIANTS
from tuning.helper import (PlotRuns, get_latest_raw_path, get_shifted_geometric_mean,
                           write_plot_tables)

# Run = the raw log row of one (instance, variant) pair
# key                  value
# n_facilities         number of facilities of the instance
# n_customers          number of customers of the instance
# seconds              wall time of the run
# nodes_evaluated      number of BnB nodes for which the lower bound was computed
# solved               optimality was proven within the time limit
# objective_value      the run's own incumbent value
# final_lower_bound    the tree's global lower bound when the run stopped
Run = dict[str, float | int | bool]
# Runs[instance][variant] = Run
Runs = dict[str, dict[str, Run]]
# instance names in the order of the raw log (sorted by file size)
Instances = list[str]


SHIFTS = {"solved_seconds": 10.0, "solved_nodes": 100.0, "unsolved_gap": 1.0, "unsolved_nodes": 100.0}
# the variant chosen in the thesis, the tables of write_plot_tables compare the other one with it
REFERENCE = "warm"


def read_log() -> tuple[Runs, Instances]:
    runs = defaultdict(dict)
    instances = []
    with open(get_latest_raw_path(LOG_DIRECTORY, OUTPUT_STEM), newline="") as file:
        for row in csv.DictReader(file):
            instance = row["instance"]
            if instance not in instances:
                instances.append(instance)
            runs[instance][row["variant"]] = {
                "n_facilities": int(row["n_facilities"]),
                "n_customers": int(row["n_customers"]),
                "seconds": float(row["seconds"]),
                "nodes_evaluated": int(row["nodes_evaluated"]),
                "solved": row["solved"] == "1",
                "objective_value": float(row["objective_value"]),
                "final_lower_bound": float(row["final_lower_bound"])
            }
    return runs, instances


def split_instances(runs: Runs, instances: Instances) -> tuple[Instances, Instances, Instances]:
    """returns (solved, unsolved, mixed)
    solved includes all instances where both variants proved optimality
    unsolved includes all instances where neither variant proved optimality
    mixed includes all instances where exactly one variant proved optimality
    """
    solved, unsolved, mixed = [], [], []
    for instance in instances:
        outcomes = {runs[instance][variant]["solved"] for variant in VARIANTS}
        if outcomes == {True}:
            solved.append(instance)
        elif outcomes == {False}:
            unsolved.append(instance)
        else:
            mixed.append(instance)
    return solved, unsolved, mixed


def get_solving_variant(runs: Runs, instance: str) -> str:
    """returns the variant that proved optimality on a mixed instance"""
    return next(variant for variant in VARIANTS if runs[instance][variant]["solved"])


def get_gap(runs: Runs, instance: str, variant: str) -> float:
    """returns the remaining gap in percent of the best incumbent found by either variant on the
    instance
    """
    best_objective = min(runs[instance][iter_variant]["objective_value"] for iter_variant in VARIANTS)
    lower_bound = runs[instance][variant]["final_lower_bound"]
    return 100.0 * max(best_objective - lower_bound, 0.0) / best_objective


def write_solved_by_instance(file_path: str, runs: Runs, solved: Instances) -> None:
    """writes one row per solved instance holding
        {variant}_seconds    wall time of the run
        {variant}_nodes      number of evaluated nodes
        speedup              cold_seconds / warm_seconds
        node_ratio           warm_nodes / cold_nodes
    """
    header = ["instance", "n_facilities", "n_customers"]
    for variant in VARIANTS:
        header += [f"{variant}_seconds", f"{variant}_nodes"]
    header += ["speedup", "node_ratio"]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for instance in solved:
            cold, warm = runs[instance]["cold"], runs[instance]["warm"]
            row = [instance, cold["n_facilities"], cold["n_customers"]]
            for variant in VARIANTS:
                run = runs[instance][variant]
                row += [f"{run['seconds']:.3f}", run["nodes_evaluated"]]
            row += [f"{cold['seconds'] / warm['seconds']:.4f}",
                    f"{warm['nodes_evaluated'] / cold['nodes_evaluated']:.4f}"]
            writer.writerow(row)


def write_unsolved_by_instance(file_path: str, runs: Runs, unsolved: Instances) -> None:
    """writes one row per unsolved instance holding
        {variant}_nodes      number of evaluated nodes within the time limit
        {variant}_gap        remaining gap in percent
        gap_ratio            warm_gap / cold_gap
    """
    header = ["instance", "n_facilities", "n_customers"]
    for variant in VARIANTS:
        header += [f"{variant}_nodes", f"{variant}_gap"]
    header.append("gap_ratio")

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for instance in unsolved:
            cold = runs[instance]["cold"]
            row = [instance, cold["n_facilities"], cold["n_customers"]]
            gaps = {}
            for variant in VARIANTS:
                gaps[variant] = get_gap(runs, instance, variant)
                row += [runs[instance][variant]["nodes_evaluated"], f"{gaps[variant]:.4f}"]
            gap_ratio = gaps["warm"] / gaps["cold"] if gaps["cold"] > 0.0 else float("nan")
            row.append(f"{gap_ratio:.4f}")
            writer.writerow(row)


def write_mixed_by_instance(file_path: str, runs: Runs, mixed: Instances) -> None:
    """writes one row per mixed instance holding
        solved_by         the variant that proved optimality
        solved_seconds    wall time of that variant
        solved_nodes      number of evaluated nodes of that variant
        unsolved_nodes    number of evaluated nodes of the other variant within the time limit
        unsolved_gap      remaining gap of the other variant in percent
    """
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["instance", "n_facilities", "n_customers", "solved_by", "solved_seconds",
                         "solved_nodes", "unsolved_nodes", "unsolved_gap"])
        for instance in mixed:
            solving_variant = get_solving_variant(runs, instance)
            other_variant = next(variant for variant in VARIANTS if variant != solving_variant)
            solving, other = runs[instance][solving_variant], runs[instance][other_variant]
            writer.writerow([
                instance, solving["n_facilities"], solving["n_customers"], solving_variant,
                f"{solving['seconds']:.3f}", solving["nodes_evaluated"], other["nodes_evaluated"],
                f"{get_gap(runs, instance, other_variant):.4f}"
            ])


def write_summary(
    file_path: str, runs: Runs, solved: Instances, unsolved: Instances, mixed: Instances
) -> None:
    """writes one row per variant holding
        total_seconds     sum of the run times over the solved instances
        total_nodes       sum of the evaluated nodes over the solved instances
        fastest_wins      number of solved instances on which this variant was faster
        median_gap        median over the unsolved instances of the remaining gap (percent)
        best_gap_wins     number of unsolved instances on which this variant had the smaller gap
        only_solver_wins  number of mixed instances on which only this variant proved optimality
    """
    fastest_wins = defaultdict(int)
    best_gap_wins = defaultdict(int)
    only_solver_wins = defaultdict(int)
    for instance in solved:
        fastest = min(VARIANTS, key=lambda variant: runs[instance][variant]["seconds"])
        fastest_wins[fastest] += 1
    for instance in unsolved:
        best = min(VARIANTS, key=lambda variant: get_gap(runs, instance, variant))
        best_gap_wins[best] += 1
    for instance in mixed:
        only_solver_wins[get_solving_variant(runs, instance)] += 1

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["variant", "total_seconds", "total_nodes", "fastest_wins", "median_gap",
                         "best_gap_wins", "only_solver_wins"])
        for variant in VARIANTS:
            seconds = [runs[instance][variant]["seconds"] for instance in solved]
            nodes = [runs[instance][variant]["nodes_evaluated"] for instance in solved]
            gaps = [get_gap(runs, instance, variant) for instance in unsolved]
            median_gap = np.median(gaps) if gaps else float("nan")
            writer.writerow([variant, f"{sum(seconds):.3f}", sum(nodes), fastest_wins[variant],
                             f"{median_gap:.4f}", best_gap_wins[variant], only_solver_wins[variant]])


def write_averages(file_path: str, runs: Runs, solved: Instances, unsolved: Instances) -> None:
    """writes one row per metric holding
        {variant}_mean                  mean of the metric over its instances
        shifted geometric mean ratio    shifted geometric mean of warm / that of cold, with the
                                        metric's shift from SHIFTS
    """
    values = {"solved_seconds": {}, "solved_nodes": {}, "unsolved_gap": {}, "unsolved_nodes": {}}
    for variant in VARIANTS:
        values["solved_seconds"][variant] = [runs[instance][variant]["seconds"] for instance in solved]
        values["solved_nodes"][variant] = [runs[instance][variant]["nodes_evaluated"]
                                           for instance in solved]
        values["unsolved_gap"][variant] = [get_gap(runs, instance, variant) for instance in unsolved]
        values["unsolved_nodes"][variant] = [runs[instance][variant]["nodes_evaluated"]
                                             for instance in unsolved]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["metric"] + [f"{variant}_mean" for variant in VARIANTS]
                        + ["shifted geometric mean ratio"])
        for metric, values_by_variant in values.items():
            means = {variant: np.mean(values_by_variant[variant]) if values_by_variant[variant]
                     else float("nan") for variant in VARIANTS}
            shifted_means = {
                variant: get_shifted_geometric_mean(values_by_variant[variant], SHIFTS[metric])
                if values_by_variant[variant] else float("nan") for variant in VARIANTS
            }
            shifted_ratio = shifted_means["warm"] / shifted_means["cold"]
            writer.writerow([metric] + [f"{means[variant]:.4f}" for variant in VARIANTS]
                            + [f"{shifted_ratio:.4f}"])


def get_plot_runs(runs: Runs, instances: Instances) -> PlotRuns:
    """returns the runs of both variants in the form write_plot_tables expects"""
    return {
        variant: {
            instance: {"seconds": runs[instance][variant]["seconds"],
                       "nodes": runs[instance][variant]["nodes_evaluated"],
                       "gap": get_gap(runs, instance, variant),
                       "solved": runs[instance][variant]["solved"]}
            for instance in instances
        }
        for variant in VARIANTS
    }


def main() -> None:
    runs, instances = read_log()
    solved, unsolved, mixed = split_instances(runs, instances)

    write_solved_by_instance(path.join(LOG_DIRECTORY, "solved_by_instance.csv"), runs, solved)
    write_unsolved_by_instance(path.join(LOG_DIRECTORY, "unsolved_by_instance.csv"), runs, unsolved)
    write_mixed_by_instance(path.join(LOG_DIRECTORY, "mixed_by_instance.csv"), runs, mixed)
    write_summary(path.join(LOG_DIRECTORY, "summary.csv"), runs, solved, unsolved, mixed)
    write_averages(path.join(LOG_DIRECTORY, "averages.csv"), runs, solved, unsolved)
    write_plot_tables(
        path.join(LOG_DIRECTORY, "plot"), get_plot_runs(runs, instances), REFERENCE, False,
        {"seconds": SHIFTS["solved_seconds"], "nodes": SHIFTS["solved_nodes"],
         "gap": SHIFTS["unsolved_gap"]}
    )
    print("Success!")


if __name__ == "__main__":
    main()
