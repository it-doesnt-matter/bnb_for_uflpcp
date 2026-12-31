import csv
from collections import defaultdict
from os import path

import numpy as np

from tuning.child_ub_heuristics_experiment import LOG_DIRECTORY, OUTPUT_STEM, SOLVERS, VARIANTS
from tuning.helper import (PlotRuns, get_latest_raw_path, get_shifted_geometric_mean,
                           write_plot_tables)

# shift of the shifted geometric mean
SHIFTS = {"seconds": 10.0, "nodes": 100.0, "gap": 1.0}

SOLVER_NAMES = [solver.name for solver in SOLVERS]
VARIANT_NAMES = [variant.name for variant in VARIANTS]
# the variant every other variant is compared against
BASELINE_VARIANT = "none"

# Run = the raw log row of one (solver, instance, variant) triple
# key                  value
# seconds              wall time of the run
# nodes_evaluated      number of BnB nodes for which the lower bound was computed
# solved               optimality was proven within the time limit
# objective_value      the run's own incumbent value
# final_lower_bound    the tree's global lower bound when the run stopped
# ub_improvements      incumbent improvements found by the heuristic on partially fixed nodes
# heuristic_share      heuristic wall time divided by the run's wall time
Run = dict[str, float | int | bool]
# Runs[solver][instance][variant] = Run
Runs = dict[str, dict[str, dict[str, Run]]]
# instance names in the order of the raw log (sorted by file size)
Instances = list[str]
# Split[solver] = the instances of one outcome class for that solver
Split = dict[str, Instances]


def read_logs() -> tuple[Runs, Instances]:
    runs = defaultdict(lambda: defaultdict(dict))
    instances = []
    for solver in SOLVER_NAMES:
        # one raw log per solver, named {OUTPUT_STEM}_{solver}_{stamp}.csv
        with open(get_latest_raw_path(LOG_DIRECTORY, f"{OUTPUT_STEM}_{solver}"), newline="") as file:
            for row in csv.DictReader(file):
                instance = row["instance"]
                if instance not in instances:
                    instances.append(instance)
                runs[solver][instance][row["variant"]] = {
                    "seconds": float(row["seconds"]),
                    "nodes_evaluated": int(row["nodes_evaluated"]),
                    "solved": row["solved"] == "1",
                    "objective_value": float(row["objective_value"]),
                    "final_lower_bound": float(row["final_lower_bound"]),
                    "ub_improvements": int(row["ub_improvements"]),
                    "heuristic_share": float(row["heuristic_share"])
                }
    return runs, instances


def split_instances(runs: Runs, instances: Instances) -> tuple[Split, Split, Split]:
    """returns (solved, unsolved, mixed), each split per solver
    solved includes all instances where every variant proved optimality
    unsolved includes all instances where no variant proved optimality
    mixed includes all instances where some but not all variants proved optimality
    """
    solved, unsolved, mixed = defaultdict(list), defaultdict(list), defaultdict(list)
    for solver in SOLVER_NAMES:
        for instance in instances:
            outcomes = {runs[solver][instance][variant]["solved"] for variant in VARIANT_NAMES}
            if outcomes == {True}:
                solved[solver].append(instance)
            elif outcomes == {False}:
                unsolved[solver].append(instance)
            else:
                mixed[solver].append(instance)
    return solved, unsolved, mixed


def get_best_known(runs: Runs, instance: str) -> float:
    """returns the best incumbent any run of any solver found on the instance"""
    return min(runs[solver][instance][variant]["objective_value"]
               for solver in SOLVER_NAMES for variant in VARIANT_NAMES)


def get_ub_gap(runs: Runs, solver: str, instance: str, variant: str) -> float:
    """returns by how many percent the run's incumbent exceeds the best known value"""
    best_known = get_best_known(runs, instance)
    objective = runs[solver][instance][variant]["objective_value"]
    return 100.0 * (objective - best_known) / best_known


def get_gap(runs: Runs, solver: str, instance: str, variant: str) -> float:
    """returns the remaining gap in percent of the best known value"""
    best_known = get_best_known(runs, instance)
    lower_bound = runs[solver][instance][variant]["final_lower_bound"]
    return 100.0 * max(best_known - lower_bound, 0.0) / best_known


def get_own_gap(runs: Runs, solver: str, instance: str, variant: str) -> float:
    """returns the run's incumbent minus its lower bound in percent of the best known value"""
    best_known = get_best_known(runs, instance)
    run = runs[solver][instance][variant]
    return 100.0 * max(run["objective_value"] - run["final_lower_bound"], 0.0) / best_known


def get_own_gap_change(runs: Runs, solver: str, instance: str, variant: str) -> float:
    """returns the run's own gap minus the own gap of BASELINE_VARIANT in percentage points
    negative means that the variant ended with a smaller gap than BASELINE_VARIANT
    """
    return (get_own_gap(runs, solver, instance, variant)
            - get_own_gap(runs, solver, instance, BASELINE_VARIANT))


def get_mixed_rank_key(runs: Runs, solver: str, instance: str, variant: str) -> tuple:
    """returns a sort key that ranks the variants on a mixed instance
    a run that proved optimality beats every run that did not
    solved runs are ordered by run time, unsolved runs by remaining gap
    """
    run = runs[solver][instance][variant]
    if run["solved"]:
        return (0, run["seconds"])
    return (1, get_gap(runs, solver, instance, variant))


def get_shared_ranks(values: list[float]) -> list[int]:
    """returns rank 1 for the smallest value, equal values share the smallest rank"""
    return [1 + sum(other < value for other in values) for value in values]


def write_by_variant(file_path: str, runs: Runs, instances: Instances) -> None:
    """writes one row per variant, for every solver and instance the row holds
    {solver}_{instance}_seconds         wall time of the run
    {solver}_{instance}_nodes           number of evaluated nodes
    {solver}_{instance}_share           heuristic wall time in percent of the run's wall time
    {solver}_{instance}_ub_gap          incumbent in percent above the best known value
    {solver}_{instance}_gap             remaining gap in percent of the best known value, 0 if solved
    {solver}_{instance}_own_gap_change  the run's incumbent minus its lower bound in percent of the
                                        best known value, minus the same value of BASELINE_VARIANT
    """
    header = ["variant"]
    for solver in SOLVER_NAMES:
        for instance in instances:
            header += [f"{solver}_{instance}_{column}" for column in
                       ["seconds", "nodes", "share", "ub_gap", "gap", "own_gap_change"]]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for variant in VARIANT_NAMES:
            row = [variant]
            for solver in SOLVER_NAMES:
                for instance in instances:
                    run = runs[solver][instance][variant]
                    row += [f"{run['seconds']:.3f}", run["nodes_evaluated"],
                            f"{100.0 * run['heuristic_share']:.3f}",
                            f"{get_ub_gap(runs, solver, instance, variant):.4f}",
                            f"{get_gap(runs, solver, instance, variant):.4f}",
                            f"{get_own_gap_change(runs, solver, instance, variant):.4f}"]
            writer.writerow(row)


def write_summary_by_variant(
    file_path: str, runs: Runs, instances: Instances, solved: Split, unsolved: Split, mixed: Split
) -> None:
    """writes one row per variant, for every solver the row holds
    {solver}_solved_count        number of instances this variant solved
    {solver}_total_seconds       sum of the run times over the solved instances
    {solver}_fastest_wins        number of solved instances on which this variant was the fastest
    {solver}_total_nodes         sum of the evaluated nodes over ALL instances
    {solver}_mean_share          mean over all instances of the heuristic's share of the wall time
                                 in percent
    {solver}_median_ub_gap       median over the unsolved instances of the incumbent gap (percent
                                 above the best known value)
    {solver}_mean_ub_gap_rank    on every unsolved instance the variants are ranked by their incumbent
                                 gap, rank 1 for the smallest, this is the mean of the ranks
    {solver}_best_ub_wins        number of unsolved instances on which this variant had the
                                 smallest incumbent gap, ties count for every tied variant
    {solver}_median_gap          median over the unsolved instances of the remaining gap (percent)
    {solver}_mean_gap_rank       as mean_ub_gap_rank, but by the remaining gap
    {solver}_best_gap_wins       number of unsolved instances on which this variant had the
                                 smallest remaining gap, ties count for every tied variant
    {solver}_total_improvements  sum over all instances of the incumbent improvements the
                                 heuristic found on partially fixed nodes
    {solver}_mixed_wins          number of mixed instances on which this variant ranked first under
                                 get_mixed_rank_key
    {solver}_sgm_seconds         shifted geometric mean of the run times over the solved instances
    {solver}_max_relative_seconds
                                 on every solved instance, this variant's run time divided by the
                                 smallest run time any variant reached there
                                 this is the largest of these ratios
    {solver}_sgm_own_gap_above_best
                                 on every unsolved instance, this variant's own gap (get_own_gap)
                                 minus the smallest own gap any variant reached there (percentage
                                 points)
                                 this is the shifted geometric mean of these differences over the
                                 unsolved instances
    {solver}_max_own_gap_above_best
                                 the largest of these differences
    """
    header = ["variant"]
    for solver in SOLVER_NAMES:
        header += [f"{solver}_{column}" for column in
                   ["solved_count", "total_seconds", "fastest_wins", "total_nodes", "mean_share",
                    "median_ub_gap", "mean_ub_gap_rank", "best_ub_wins", "median_gap",
                    "mean_gap_rank", "best_gap_wins", "total_improvements", "mixed_wins",
                    "sgm_seconds", "max_relative_seconds", "sgm_own_gap_above_best",
                    "max_own_gap_above_best"]]

    # wins and ranks need the comparison across variants first
    fastest_wins = {solver: defaultdict(int) for solver in SOLVER_NAMES}
    mixed_wins = {solver: defaultdict(int) for solver in SOLVER_NAMES}
    ub_gap_ranks = {solver: defaultdict(list) for solver in SOLVER_NAMES}
    gap_ranks = {solver: defaultdict(list) for solver in SOLVER_NAMES}
    for solver in SOLVER_NAMES:
        for instance in solved[solver]:
            fastest = min(VARIANT_NAMES,
                          key=lambda variant: runs[solver][instance][variant]["seconds"])
            fastest_wins[solver][fastest] += 1
        for instance in unsolved[solver]:
            ub_gaps = [get_ub_gap(runs, solver, instance, variant) for variant in VARIANT_NAMES]
            gaps = [get_gap(runs, solver, instance, variant) for variant in VARIANT_NAMES]
            for variant, ub_rank, rank in zip(VARIANT_NAMES, get_shared_ranks(ub_gaps),
                                              get_shared_ranks(gaps)):
                ub_gap_ranks[solver][variant].append(ub_rank)
                gap_ranks[solver][variant].append(rank)
        for instance in mixed[solver]:
            best = min(VARIANT_NAMES,
                       key=lambda variant: get_mixed_rank_key(runs, solver, instance, variant))
            mixed_wins[solver][best] += 1
    best_seconds = {solver: [min(runs[solver][instance][variant]["seconds"]
                                 for variant in VARIANT_NAMES)
                             for instance in solved[solver]]
                    for solver in SOLVER_NAMES}
    best_own_gaps = {solver: [min(get_own_gap(runs, solver, instance, variant)
                                  for variant in VARIANT_NAMES)
                              for instance in unsolved[solver]]
                     for solver in SOLVER_NAMES}

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for variant in VARIANT_NAMES:
            row = [variant]
            for solver in SOLVER_NAMES:
                solver_runs = runs[solver]
                solved_count = len(solved[solver]) + sum(solver_runs[instance][variant]["solved"]
                                                         for instance in mixed[solver])
                seconds = [solver_runs[instance][variant]["seconds"] for instance in solved[solver]]
                nodes = [solver_runs[instance][variant]["nodes_evaluated"] for instance in instances]
                shares = [100.0 * solver_runs[instance][variant]["heuristic_share"]
                          for instance in instances]
                improvements = [solver_runs[instance][variant]["ub_improvements"]
                                for instance in instances]
                ub_gaps = [get_ub_gap(runs, solver, instance, variant)
                           for instance in unsolved[solver]]
                gaps = [get_gap(runs, solver, instance, variant) for instance in unsolved[solver]]
                ub_ranks = ub_gap_ranks[solver][variant]
                ranks = gap_ranks[solver][variant]
                relative_seconds = [value / best
                                    for value, best in zip(seconds, best_seconds[solver])]
                own_gaps_above_best = [get_own_gap(runs, solver, instance, variant) - best
                                       for instance, best in zip(unsolved[solver],
                                                                 best_own_gaps[solver])]
                sgm_seconds = (get_shifted_geometric_mean(seconds, SHIFTS["seconds"])
                               if seconds else float("nan"))
                sgm_own_gap_above_best = (
                    get_shifted_geometric_mean(own_gaps_above_best, SHIFTS["gap"])
                    if own_gaps_above_best else float("nan"))
                row += [
                    solved_count, f"{sum(seconds):.3f}", fastest_wins[solver][variant], sum(nodes),
                    f"{np.mean(shares):.3f}",
                    f"{np.median(ub_gaps) if ub_gaps else float('nan'):.4f}",
                    f"{np.mean(ub_ranks) if ub_ranks else float('nan'):.4f}",
                    sum(rank == 1 for rank in ub_ranks),
                    f"{np.median(gaps) if gaps else float('nan'):.4f}",
                    f"{np.mean(ranks) if ranks else float('nan'):.4f}",
                    sum(rank == 1 for rank in ranks),
                    sum(improvements), mixed_wins[solver][variant],
                    f"{sgm_seconds:.4f}",
                    f"{max(relative_seconds) if relative_seconds else float('nan'):.4f}",
                    f"{sgm_own_gap_above_best:.4f}",
                    f"{max(own_gaps_above_best) if own_gaps_above_best else float('nan'):.4f}"
                ]
            writer.writerow(row)


def get_plot_runs(runs: Runs, instances: Instances, solver: str) -> PlotRuns:
    """returns the runs of solver in the form write_plot_tables expects, with the gap of get_own_gap"""
    return {
        variant: {
            instance: {"seconds": runs[solver][instance][variant]["seconds"],
                       "nodes": runs[solver][instance][variant]["nodes_evaluated"],
                       "gap": get_own_gap(runs, solver, instance, variant),
                       "solved": runs[solver][instance][variant]["solved"]}
            for instance in instances
        }
        for variant in VARIANT_NAMES
    }


def main() -> None:
    runs, instances = read_logs()
    solved, unsolved, mixed = split_instances(runs, instances)

    write_by_variant(path.join(LOG_DIRECTORY, "by_variant.csv"), runs, instances)
    write_summary_by_variant(path.join(LOG_DIRECTORY, "summary_by_variant.csv"),
                             runs, instances, solved, unsolved, mixed)
    for solver in SOLVER_NAMES:
        write_plot_tables(path.join(LOG_DIRECTORY, f"plot_{solver}"),
                          get_plot_runs(runs, instances, solver), BASELINE_VARIANT, True, SHIFTS)
    print("Success!")


if __name__ == "__main__":
    main()
