import csv
from collections import defaultdict
from os import path

import numpy as np

from tuning.dd_visit_order_experiment import LOG_DIRECTORY, OUTPUT_STEM, VARIANTS
from tuning.helper import (PlotRuns, get_latest_raw_path, get_shifted_geometric_mean,
                           write_plot_tables)

# every ratio is taken against the natural order
REFERENCE = "natural"
# row order of the tables with one row per variant
# REFERENCE first, then the others in the order of VARIANTS
# so that a line plot over the rows starts at REFERENCE
VARIANT_ROWS = [REFERENCE] + [variant for variant in VARIANTS if variant != REFERENCE]
SHIFTS = {"seconds": 10.0, "nodes": 100.0, "gap": 1.0}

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
    solved includes all instances where every variant proved optimality
    unsolved includes all instances where no variant proved optimality
    mixed includes all instances where some but not all variants proved optimality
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


def get_gap(runs: Runs, instance: str, variant: str) -> float:
    """returns the remaining gap in percent of the best incumbent found by any variant on the instance"""
    best_objective = min(runs[instance][iter_variant]["objective_value"] for iter_variant in VARIANTS)
    lower_bound = runs[instance][variant]["final_lower_bound"]
    return 100.0 * max(best_objective - lower_bound, 0.0) / best_objective


def get_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0.0 else float("nan")


def write_solved_by_instance(file_path: str, runs: Runs, solved: Instances) -> None:
    """writes one row per solved instance holding
        {variant}_seconds          wall time of the run
        {variant}_nodes            number of evaluated nodes
        {variant}_seconds_ratio    {variant}_seconds / {REFERENCE}_seconds
        {variant}_node_ratio       {variant}_nodes / {REFERENCE}_nodes
    """
    header = ["instance", "n_facilities", "n_customers"]
    for variant in VARIANTS:
        header += [f"{variant}_seconds", f"{variant}_nodes"]
    for variant in VARIANTS:
        header += [f"{variant}_seconds_ratio", f"{variant}_node_ratio"]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for instance in solved:
            reference = runs[instance][REFERENCE]
            row = [instance, reference["n_facilities"], reference["n_customers"]]
            for variant in VARIANTS:
                run = runs[instance][variant]
                row += [f"{run['seconds']:.3f}", run["nodes_evaluated"]]
            for variant in VARIANTS:
                run = runs[instance][variant]
                row += [f"{get_ratio(run['seconds'], reference['seconds']):.4f}",
                        f"{get_ratio(run['nodes_evaluated'], reference['nodes_evaluated']):.4f}"]
            writer.writerow(row)


def write_unsolved_by_instance(file_path: str, runs: Runs, unsolved: Instances) -> None:
    """writes one row per unsolved instance holding
        {variant}_nodes         number of evaluated nodes within the time limit
        {variant}_gap           remaining gap in percent
        {variant}_gap_ratio     {variant}_gap / {REFERENCE}_gap
        {variant}_node_ratio    {variant}_nodes / {REFERENCE}_nodes
    """
    header = ["instance", "n_facilities", "n_customers"]
    for variant in VARIANTS:
        header += [f"{variant}_nodes", f"{variant}_gap"]
    for variant in VARIANTS:
        header += [f"{variant}_gap_ratio", f"{variant}_node_ratio"]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for instance in unsolved:
            reference = runs[instance][REFERENCE]
            reference_gap = get_gap(runs, instance, REFERENCE)
            row = [instance, reference["n_facilities"], reference["n_customers"]]
            for variant in VARIANTS:
                row += [runs[instance][variant]["nodes_evaluated"],
                        f"{get_gap(runs, instance, variant):.4f}"]
            for variant in VARIANTS:
                run = runs[instance][variant]
                row += [f"{get_ratio(get_gap(runs, instance, variant), reference_gap):.4f}",
                        f"{get_ratio(run['nodes_evaluated'], reference['nodes_evaluated']):.4f}"]
            writer.writerow(row)


def write_mixed_by_instance(file_path: str, runs: Runs, mixed: Instances) -> None:
    """writes one row per (mixed instance, variant) pair holding
    solved     1 if the variant proved optimality, 0 otherwise
    seconds    wall time of the run
    nodes      number of evaluated nodes
    gap        remaining gap in percent, 0 if the variant proved optimality
    """
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["instance", "n_facilities", "n_customers", "variant", "solved", "seconds",
                         "nodes", "gap"])
        for instance in mixed:
            for variant in VARIANTS:
                run = runs[instance][variant]
                writer.writerow([
                    instance, run["n_facilities"], run["n_customers"], variant, int(run["solved"]),
                    f"{run['seconds']:.3f}", run["nodes_evaluated"],
                    f"{get_gap(runs, instance, variant):.4f}"
                ])


def write_gap_by_variant(file_path: str, runs: Runs, unsolved: Instances) -> None:
    """writes one row per variant in the order of VARIANT_ROWS
    column {instance}   the remaining gap in percent
    """
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["variant"] + unsolved)
        for variant in VARIANT_ROWS:
            gaps = [get_gap(runs, instance, variant) for instance in unsolved]
            writer.writerow([variant] + [f"{gap:.4f}" for gap in gaps])


def write_summary(
    file_path: str, runs: Runs, solved: Instances, unsolved: Instances, mixed: Instances
) -> None:
    """writes one row per variant in the order of VARIANT_ROWS holding
    solved_count         number of instances this variant solved, counted over all instances
    sgm_seconds          shifted geometric mean of the run times over the solved instances
    sgm_nodes            shifted geometric mean of the evaluated nodes over the solved instances
    fastest_wins         number of solved instances on which this variant was the fastest
    mean_seconds_rank    on every solved instance the variants are sorted by run time, the fastest
                         gets rank 1 and the slowest rank len(VARIANTS); this is the mean of the
                         ranks this variant received over the solved instances
    sgm_gap              shifted geometric mean over the unsolved instances of the remaining gap
                         (percent)
    sgm_unsolved_nodes   shifted geometric mean of the evaluated nodes within the time limit over
                         the unsolved instances
    mean_gap_rank        as mean_seconds_rank, with the variants sorted by remaining gap on every
                         unsolved instance
    best_gap_wins        number of unsolved instances on which this variant had the smallest gap
    sgm_gap_above_best   on every unsolved instance, this variant's gap minus the smallest gap any
                         variant reached there (percentage points)
                         this is the shifted geometric mean of these differences over the unsolved
                         instances
    max_gap_above_best   the largest of these differences
    """
    fastest_wins = defaultdict(int)
    best_gap_wins = defaultdict(int)
    seconds_ranks = defaultdict(list)
    gap_ranks = defaultdict(list)
    for instance in solved:
        order = sorted(VARIANTS, key=lambda variant: runs[instance][variant]["seconds"])
        fastest_wins[order[0]] += 1
        for rank, variant in enumerate(order, start=1):
            seconds_ranks[variant].append(rank)
    for instance in unsolved:
        order = sorted(VARIANTS, key=lambda variant: get_gap(runs, instance, variant))
        best_gap_wins[order[0]] += 1
        for rank, variant in enumerate(order, start=1):
            gap_ranks[variant].append(rank)
    best_gaps = [min(get_gap(runs, instance, variant) for variant in VARIANTS)
                 for instance in unsolved]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["variant", "solved_count", "sgm_seconds", "sgm_nodes", "fastest_wins",
                         "mean_seconds_rank", "sgm_gap", "sgm_unsolved_nodes", "mean_gap_rank",
                         "best_gap_wins", "sgm_gap_above_best", "max_gap_above_best"])
        for variant in VARIANT_ROWS:
            solved_count = len(solved) + sum(runs[instance][variant]["solved"] for instance in mixed)
            seconds = [runs[instance][variant]["seconds"] for instance in solved]
            nodes = [runs[instance][variant]["nodes_evaluated"] for instance in solved]
            gaps = [get_gap(runs, instance, variant) for instance in unsolved]
            unsolved_nodes = [runs[instance][variant]["nodes_evaluated"] for instance in unsolved]
            sgm_seconds = (get_shifted_geometric_mean(seconds, SHIFTS["seconds"]) if solved
                           else float("nan"))
            sgm_nodes = get_shifted_geometric_mean(nodes, SHIFTS["nodes"]) if solved else float("nan")
            mean_seconds_rank = np.mean(seconds_ranks[variant]) if solved else float("nan")
            sgm_gap = get_shifted_geometric_mean(gaps, SHIFTS["gap"]) if gaps else float("nan")
            sgm_unsolved_nodes = (get_shifted_geometric_mean(unsolved_nodes, SHIFTS["nodes"])
                                  if unsolved else float("nan"))
            mean_gap_rank = np.mean(gap_ranks[variant]) if unsolved else float("nan")
            gaps_above_best = [gap - best_gap for gap, best_gap in zip(gaps, best_gaps)]
            sgm_gap_above_best = (get_shifted_geometric_mean(gaps_above_best, SHIFTS["gap"])
                                  if unsolved else float("nan"))
            max_gap_above_best = max(gaps_above_best) if unsolved else float("nan")
            writer.writerow([variant, solved_count, f"{sgm_seconds:.4f}", f"{sgm_nodes:.4f}",
                             fastest_wins[variant], f"{mean_seconds_rank:.4f}", f"{sgm_gap:.4f}",
                             f"{sgm_unsolved_nodes:.4f}", f"{mean_gap_rank:.4f}",
                             best_gap_wins[variant], f"{sgm_gap_above_best:.4f}",
                             f"{max_gap_above_best:.4f}"])


def get_plot_runs(runs: Runs, instances: Instances) -> PlotRuns:
    """returns the runs of every variant in the form write_plot_tables expects"""
    return {
        variant: {
            instance: {"seconds": runs[instance][variant]["seconds"],
                       "nodes": runs[instance][variant]["nodes_evaluated"],
                       "gap": get_gap(runs, instance, variant),
                       "solved": runs[instance][variant]["solved"]}
            for instance in instances
        }
        for variant in VARIANT_ROWS
    }


def main() -> None:
    runs, instances = read_log()
    solved, unsolved, mixed = split_instances(runs, instances)

    write_solved_by_instance(path.join(LOG_DIRECTORY, "solved_by_instance.csv"), runs, solved)
    write_unsolved_by_instance(path.join(LOG_DIRECTORY, "unsolved_by_instance.csv"), runs, unsolved)
    write_mixed_by_instance(path.join(LOG_DIRECTORY, "mixed_by_instance.csv"), runs, mixed)
    write_gap_by_variant(path.join(LOG_DIRECTORY, "gap_by_variant.csv"), runs, unsolved)
    write_summary(path.join(LOG_DIRECTORY, "summary.csv"), runs, solved, unsolved, mixed)
    write_plot_tables(path.join(LOG_DIRECTORY, "plot"), get_plot_runs(runs, instances),
                      REFERENCE, True, SHIFTS)
    print("Success!")


if __name__ == "__main__":
    main()
