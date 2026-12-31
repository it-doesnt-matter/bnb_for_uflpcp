import csv
from collections import defaultdict
from os import path

import numpy as np

from tuning.helper import (PlotRuns, get_latest_raw_path, get_shifted_geometric_mean,
                           write_plot_tables)
from tuning.pseudocost_init_experiment import LOG_DIRECTORY, OUTPUT_STEM, PART_SUFFIXES, VARIANTS

SHIFTS = {"seconds": 10.0, "nodes": 100.0, "gap": 1.0}
VARIANT_NAMES = [variant.name for variant in VARIANTS]
# the variant chosen in the thesis, the tables of write_plot_tables compare the other one with it
REFERENCE = "pseudocost"

# Run = the raw log row of one (instance, variant) pair
# key                  value
# seconds              wall time of the run
# solved               optimality was proven within the time limit
# nodes_popped         number of BnB nodes taken from the heap
# nodes_evaluated      number of BnB nodes for which the lower bound was computed
# objective_value      the run's own incumbent value
# final_lower_bound    the tree's global lower bound when the run stopped
# probes               number of volume algorithm runs spent on probing
# branching_seconds    time spent choosing branching facilities, probing included
Run = dict[str, float | int | bool]
# Runs[instance][variant name] = Run
Runs = dict[str, dict[str, Run]]
# instance names in the order of the raw logs (sorted by file size within each part)
Instances = list[str]


def read_logs() -> tuple[Runs, Instances]:
    runs = defaultdict(dict)
    instances = []
    for part in range(len(PART_SUFFIXES)):
        # one raw log per part, named {OUTPUT_STEM}_part{part}_{stamp}.csv
        with open(get_latest_raw_path(LOG_DIRECTORY, f"{OUTPUT_STEM}_part{part}"), newline="") as file:
            for row in csv.DictReader(file):
                instance = row["instance"]
                if instance not in instances:
                    instances.append(instance)
                runs[instance][row["variant"]] = {
                    "seconds": float(row["seconds"]),
                    "solved": row["solved"] == "1",
                    "nodes_popped": int(row["nodes_popped"]),
                    "nodes_evaluated": int(row["nodes_evaluated"]),
                    "objective_value": float(row["objective_value"]),
                    "final_lower_bound": float(row["final_lower_bound"]),
                    "probes": int(row["probes"]),
                    "branching_seconds": float(row["branching_seconds"])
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
        outcomes = {runs[instance][variant]["solved"] for variant in VARIANT_NAMES}
        if outcomes == {True}:
            solved.append(instance)
        elif outcomes == {False}:
            unsolved.append(instance)
        else:
            mixed.append(instance)
    return solved, unsolved, mixed


def get_gap(runs: Runs, instance: str, variant: str) -> float:
    """returns the remaining gap in percent of the best incumbent found across ALL variants on the
    instance, 0 if the run proved optimality
    """
    # the tree's lower bound is not raised when the last node is pruned
    if runs[instance][variant]["solved"]:
        return 0.0
    best_objective = min(runs[instance][iter_variant]["objective_value"]
                         for iter_variant in VARIANT_NAMES)
    lower_bound = runs[instance][variant]["final_lower_bound"]
    return 100.0 * max(best_objective - lower_bound, 0.0) / best_objective


def get_mixed_rank_key(runs: Runs, instance: str, variant: str) -> tuple:
    """returns a sort key that ranks the variants on a mixed instance
    a run that proved optimality beats every run that did not,
    solved runs are ordered by run time, unsolved runs by remaining gap
    """
    run = runs[instance][variant]
    if run["solved"]:
        return (0, run["seconds"])
    return (1, get_gap(runs, instance, variant))


def write_seconds_by_variant(file_path: str, runs: Runs, solved: Instances) -> None:
    """writes one row per variant
        column {instance}    the run time in seconds
        column sgm           the shifted geometric mean of the run times over the solved instances
    """
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["variant"] + solved + ["sgm"])
        for variant in VARIANT_NAMES:
            seconds = [runs[instance][variant]["seconds"] for instance in solved]
            writer.writerow([variant] + [f"{value:.3f}" for value in seconds]
                            + [f"{get_shifted_geometric_mean(seconds, SHIFTS['seconds']):.4f}"])


def write_nodes_by_variant(file_path: str, runs: Runs, solved: Instances) -> None:
    """writes one row per variant
        column {instance}    the number of evaluated nodes of that run
        column sgm           the shifted geometric mean of the node counts over the solved instances
    """
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["variant"] + solved + ["sgm"])
        for variant in VARIANT_NAMES:
            nodes = [runs[instance][variant]["nodes_evaluated"] for instance in solved]
            writer.writerow([variant] + nodes
                            + [f"{get_shifted_geometric_mean(nodes, SHIFTS['nodes']):.4f}"])


def write_gap_by_variant(file_path: str, runs: Runs, unsolved: Instances) -> None:
    """writes one row per variant
        column {instance}    the remaining gap in percent
        column sgm           the shifted geometric mean of the gaps over the unsolved instances
    """
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["variant"] + unsolved + ["sgm"])
        for variant in VARIANT_NAMES:
            gaps = [get_gap(runs, instance, variant) for instance in unsolved]
            writer.writerow([variant] + [f"{gap:.4f}" for gap in gaps]
                            + [f"{get_shifted_geometric_mean(gaps, SHIFTS['gap']):.4f}"])


def write_mixed_by_variant(file_path: str, runs: Runs, mixed: Instances) -> None:
    """writes one row per variant, for every mixed instance the row holds
        {instance}_solved    1 if the run proved optimality, 0 otherwise
        {instance}_seconds   run time of the run
        {instance}_gap       remaining gap in percent, 0 if the run proved optimality
    """
    header = ["variant"]
    for instance in mixed:
        header += [f"{instance}_solved", f"{instance}_seconds", f"{instance}_gap"]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for variant in VARIANT_NAMES:
            row = [variant]
            for instance in mixed:
                run = runs[instance][variant]
                row += [int(run["solved"]), f"{run['seconds']:.3f}",
                        f"{get_gap(runs, instance, variant):.4f}"]
            writer.writerow(row)


def write_summary_by_variant(
    file_path: str, runs: Runs, instances: Instances, solved: Instances, unsolved: Instances,
    mixed: Instances
) -> None:
    """writes one row per variant
    solved_count            number of instances this variant solved, counted over all instances
    sgm_seconds             shifted geometric mean of the run times over the solved instances
    sgm_nodes               shifted geometric mean of the evaluated nodes over the solved instances
    fastest_wins            number of solved instances on which this variant was the fastest
    sgm_gap                 shifted geometric mean over the unsolved instances of the remaining gap
                            (percent)
    mean_gap_rank           on every unsolved instance the variants are sorted by their gap
                            the smallest gap gets rank 1 and the largest rank len(VARIANTS)
                            this is the mean of the ranks this variant received over the
                            unsolved instances
    best_gap_wins           number of unsolved instances on which this variant had the smallest gap
    mixed_wins              number of mixed instances on which this variant ranked first under
                            get_mixed_rank_key
    mean_branching_share    mean over all instances of branching_seconds / seconds
    mean_probes_per_node    mean over all instances of probes / nodes_popped
    """
    header = ["variant", "solved_count", "sgm_seconds", "sgm_nodes", "fastest_wins", "sgm_gap",
              "mean_gap_rank", "best_gap_wins", "mixed_wins", "mean_branching_share",
              "mean_probes_per_node"]

    # wins and ranks need the comparison across variants first
    fastest_wins = defaultdict(int)
    best_gap_wins = defaultdict(int)
    mixed_wins = defaultdict(int)
    gap_ranks = defaultdict(list)
    for instance in solved:
        fastest = min(VARIANT_NAMES, key=lambda variant: runs[instance][variant]["seconds"])
        fastest_wins[fastest] += 1
    for instance in unsolved:
        order = sorted(VARIANT_NAMES, key=lambda variant: get_gap(runs, instance, variant))
        best_gap_wins[order[0]] += 1
        for rank, variant in enumerate(order, start=1):
            gap_ranks[variant].append(rank)
    for instance in mixed:
        best = min(VARIANT_NAMES, key=lambda variant: get_mixed_rank_key(runs, instance, variant))
        mixed_wins[best] += 1

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for variant in VARIANT_NAMES:
            solved_count = len(solved) + sum(runs[instance][variant]["solved"] for instance in mixed)
            seconds = [runs[instance][variant]["seconds"] for instance in solved]
            nodes = [runs[instance][variant]["nodes_evaluated"] for instance in solved]
            gaps = [get_gap(runs, instance, variant) for instance in unsolved]
            sgm_seconds = (get_shifted_geometric_mean(seconds, SHIFTS["seconds"]) if solved
                           else float("nan"))
            sgm_nodes = (get_shifted_geometric_mean(nodes, SHIFTS["nodes"]) if solved
                         else float("nan"))
            sgm_gap = get_shifted_geometric_mean(gaps, SHIFTS["gap"]) if gaps else float("nan")
            mean_gap_rank = np.mean(gap_ranks[variant]) if unsolved else float("nan")
            branching_share = np.mean([runs[instance][variant]["branching_seconds"]
                                       / runs[instance][variant]["seconds"]
                                       for instance in instances])
            probes_per_node = np.mean([runs[instance][variant]["probes"]
                                       / max(runs[instance][variant]["nodes_popped"], 1)
                                       for instance in instances])
            writer.writerow([variant, solved_count, f"{sgm_seconds:.4f}", f"{sgm_nodes:.4f}",
                             fastest_wins[variant], f"{sgm_gap:.4f}", f"{mean_gap_rank:.4f}",
                             best_gap_wins[variant], mixed_wins[variant],
                             f"{branching_share:.4f}", f"{probes_per_node:.4f}"])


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
        for variant in VARIANT_NAMES
    }


def main() -> None:
    runs, instances = read_logs()
    solved, unsolved, mixed = split_instances(runs, instances)

    write_seconds_by_variant(path.join(LOG_DIRECTORY, "seconds_by_variant.csv"), runs, solved)
    write_nodes_by_variant(path.join(LOG_DIRECTORY, "nodes_by_variant.csv"), runs, solved)
    write_gap_by_variant(path.join(LOG_DIRECTORY, "gap_by_variant.csv"), runs, unsolved)
    write_mixed_by_variant(path.join(LOG_DIRECTORY, "mixed_by_variant.csv"), runs, mixed)
    write_summary_by_variant(path.join(LOG_DIRECTORY, "summary_by_variant.csv"),
                             runs, instances, solved, unsolved, mixed)
    write_plot_tables(path.join(LOG_DIRECTORY, "plot"), get_plot_runs(runs, instances),
                      REFERENCE, False, SHIFTS)
    print("Success!")


if __name__ == "__main__":
    main()
