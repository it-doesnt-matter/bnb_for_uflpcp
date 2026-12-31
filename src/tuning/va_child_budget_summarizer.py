import csv
from collections import defaultdict
from os import path

import numpy as np

from tuning.helper import (PlotRuns, get_latest_raw_path, get_shifted_geometric_mean,
                           write_plot_tables)
from tuning.va_child_budget_experiment import CHILD_BUDGETS, LOG_DIRECTORY, OUTPUT_STEM

SEED_NAME = "min_c"
REFERENCE = 200
SHIFTS = {"seconds": 10.0, "nodes": 100.0, "gap": 1.0}

# Run = the raw log row of one (instance, child budget) pair
# key                  value
# seconds              wall time of the run
# nodes_evaluated      number of BnB nodes for which the lower bound was computed
# solved               optimality was proven within the time limit
# objective_value      the run's own incumbent value
# final_lower_bound    the tree's global lower bound when the run stopped
Run = dict[str, float | int | bool]
# Runs[instance][child budget] = Run
Runs = dict[str, dict[int, Run]]
# instance names in the order of the raw log (sorted by file size)
Instances = list[str]


def read_log() -> tuple[Runs, Instances]:
    runs = defaultdict(dict)
    instances = []
    # the raw log of the seed is named {OUTPUT_STEM}_{SEED_NAME}_{stamp}.csv
    raw_path = get_latest_raw_path(LOG_DIRECTORY, f"{OUTPUT_STEM}_{SEED_NAME}")
    with open(raw_path, newline="") as file:
        for row in csv.DictReader(file):
            instance = row["instance"]
            if instance not in instances:
                instances.append(instance)
            runs[instance][int(row["child_max_iterations"])] = {
                "seconds": float(row["seconds"]),
                "nodes_evaluated": int(row["nodes_evaluated"]),
                "solved": row["solved"] == "1",
                "objective_value": float(row["objective_value"]),
                "final_lower_bound": float(row["final_lower_bound"])
            }
    return runs, instances


def split_instances(runs: Runs, instances: Instances) -> tuple[Instances, Instances, Instances]:
    """returns (solved, unsolved, mixed)
    solved includes all instances where every run proved optimality
    unsolved includes all instances where no run proved optimality
    mixed includes all instances where some but not all runs proved optimality
    """
    solved, unsolved, mixed = [], [], []
    for instance in instances:
        outcomes = {runs[instance][budget]["solved"] for budget in CHILD_BUDGETS}
        if outcomes == {True}:
            solved.append(instance)
        elif outcomes == {False}:
            unsolved.append(instance)
        else:
            mixed.append(instance)
    return solved, unsolved, mixed


def get_gap(runs: Runs, instance: str, budget: int) -> float:
    """returns the remaining gap in percent of the best incumbent found across ALL runs on the
    instance
    """
    # the best incumbent any child budget found on the instance
    best_objective = min(runs[instance][iter_budget]["objective_value"]
                         for iter_budget in CHILD_BUDGETS)
    lower_bound = runs[instance][budget]["final_lower_bound"]
    return 100.0 * max(best_objective - lower_bound, 0.0) / best_objective


def get_mixed_rank_key(runs: Runs, instance: str, budget: int) -> tuple:
    """returns a sort key that ranks the budgets on a mixed instance
    a run that proved optimality beats every run that did not,
    solved runs are ordered by run time, unsolved runs by remaining gap
    """
    run = runs[instance][budget]
    if run["solved"]:
        return (0, run["seconds"])
    return (1, get_gap(runs, instance, budget))


def write_seconds_by_budget(file_path: str, runs: Runs, solved: Instances) -> None:
    """writes one row per child budget
        column {instance}   the run time in seconds
        column sgm          the shifted geometric mean of the run times over the solved instances
    """
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["child_max_iterations"] + solved + ["sgm"])
        for budget in CHILD_BUDGETS:
            seconds = [runs[instance][budget]["seconds"] for instance in solved]
            row = [budget] + [f"{value:.3f}" for value in seconds]
            row.append(f"{get_shifted_geometric_mean(seconds, SHIFTS['seconds']):.4f}")
            writer.writerow(row)


def write_nodes_by_budget(file_path: str, runs: Runs, solved: Instances) -> None:
    """writes one row per child budget
        column {instance}   the number of evaluated nodes of that run
        column sgm          the shifted geometric mean of the node counts over the solved instances
    """
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["child_max_iterations"] + solved + ["sgm"])
        for budget in CHILD_BUDGETS:
            nodes = [runs[instance][budget]["nodes_evaluated"] for instance in solved]
            row = [budget] + nodes
            row.append(f"{get_shifted_geometric_mean(nodes, SHIFTS['nodes']):.4f}")
            writer.writerow(row)


def write_gap_by_budget(file_path: str, runs: Runs, unsolved: Instances) -> None:
    """writes one row per child budget
        column {instance}   the remaining gap in percent
        column sgm          the shifted geometric mean of the gaps over the unsolved instances
    """
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["child_max_iterations"] + unsolved + ["sgm"])
        for budget in CHILD_BUDGETS:
            gaps = [get_gap(runs, instance, budget) for instance in unsolved]
            row = [budget] + [f"{gap:.4f}" for gap in gaps]
            row.append(f"{get_shifted_geometric_mean(gaps, SHIFTS['gap']):.4f}")
            writer.writerow(row)


def write_mixed_by_budget(file_path: str, runs: Runs, mixed: Instances) -> None:
    """writes one row per child budget, for every mixed instance the row holds
        {instance}_solved   1 if the run proved optimality, 0 otherwise
        {instance}_seconds  run time of the run
        {instance}_gap      remaining gap in percent, 0 if the run proved optimality
    """
    header = ["child_max_iterations"]
    for instance in mixed:
        header += [f"{instance}_solved", f"{instance}_seconds", f"{instance}_gap"]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for budget in CHILD_BUDGETS:
            row = [budget]
            for instance in mixed:
                run = runs[instance][budget]
                row += [int(run["solved"]), f"{run['seconds']:.3f}",
                        f"{get_gap(runs, instance, budget):.4f}"]
            writer.writerow(row)


def write_summary_by_budget(
    file_path: str, runs: Runs, solved: Instances, unsolved: Instances, mixed: Instances
) -> None:
    """writes one row per child budget with the columns
    solved_count    number of instances this budget solved, counted over all instances
    sgm_seconds     shifted geometric mean of the run times over the solved instances
    sgm_nodes       shifted geometric mean of the evaluated nodes over the solved instances
    fastest_wins    number of solved instances on which this budget was the fastest
    sgm_gap         shifted geometric mean over the unsolved instances of the remaining gap
                    (percent)
    mean_gap_rank   on every unsolved instance the budgets are sorted by their gap
                    the smallest gap gets rank 1 and the largest rank len(CHILD_BUDGETS)
                    this is the mean of the ranks this budget received over the unsolved
                    instances
    best_gap_wins   number of unsolved instances on which this budget had the smallest gap
    mixed_wins      number of mixed instances on which this budget ranked first under
                    get_mixed_rank_key
    sgm_gap_above_best      on every unsolved instance, this budget's gap minus the smallest gap
                            any budget reached there (percentage points)
                            this is the shifted geometric mean of these differences over the
                            unsolved instances
    max_gap_above_best      the largest of these differences
    """
    header = ["child_max_iterations", "solved_count", "sgm_seconds", "sgm_nodes", "fastest_wins",
              "sgm_gap", "mean_gap_rank", "best_gap_wins", "mixed_wins", "sgm_gap_above_best",
              "max_gap_above_best"]

    fastest_wins = defaultdict(int)
    best_gap_wins = defaultdict(int)
    mixed_wins = defaultdict(int)
    gap_ranks = defaultdict(list)
    for instance in solved:
        fastest = min(CHILD_BUDGETS, key=lambda budget: runs[instance][budget]["seconds"])
        fastest_wins[fastest] += 1
    for instance in unsolved:
        order = sorted(CHILD_BUDGETS, key=lambda budget: get_gap(runs, instance, budget))
        best_gap_wins[order[0]] += 1
        for rank, budget in enumerate(order, start=1):
            gap_ranks[budget].append(rank)
    for instance in mixed:
        best = min(CHILD_BUDGETS, key=lambda budget: get_mixed_rank_key(runs, instance, budget))
        mixed_wins[best] += 1
    best_gaps = [min(get_gap(runs, instance, budget) for budget in CHILD_BUDGETS)
                 for instance in unsolved]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for budget in CHILD_BUDGETS:
            solved_count = len(solved) + sum(runs[instance][budget]["solved"]
                                             for instance in mixed)
            seconds = [runs[instance][budget]["seconds"] for instance in solved]
            nodes = [runs[instance][budget]["nodes_evaluated"] for instance in solved]
            gaps = [get_gap(runs, instance, budget) for instance in unsolved]
            sgm_seconds = (get_shifted_geometric_mean(seconds, SHIFTS["seconds"]) if solved
                           else float("nan"))
            sgm_nodes = (get_shifted_geometric_mean(nodes, SHIFTS["nodes"]) if solved
                         else float("nan"))
            sgm_gap = get_shifted_geometric_mean(gaps, SHIFTS["gap"]) if gaps else float("nan")
            mean_gap_rank = np.mean(gap_ranks[budget]) if unsolved else float("nan")
            gaps_above_best = [gap - best_gap for gap, best_gap in zip(gaps, best_gaps)]
            sgm_gap_above_best = (get_shifted_geometric_mean(gaps_above_best, SHIFTS["gap"])
                                  if unsolved else float("nan"))
            max_gap_above_best = max(gaps_above_best) if unsolved else float("nan")
            writer.writerow([budget, solved_count, f"{sgm_seconds:.4f}", f"{sgm_nodes:.4f}",
                             fastest_wins[budget], f"{sgm_gap:.4f}", f"{mean_gap_rank:.4f}",
                             best_gap_wins[budget], mixed_wins[budget],
                             f"{sgm_gap_above_best:.4f}", f"{max_gap_above_best:.4f}"])


def get_plot_runs(runs: Runs, instances: Instances) -> PlotRuns:
    """returns the runs of every child budget in the form write_plot_tables expects"""
    return {
        str(budget): {
            instance: {"seconds": runs[instance][budget]["seconds"],
                       "nodes": runs[instance][budget]["nodes_evaluated"],
                       "gap": get_gap(runs, instance, budget),
                       "solved": runs[instance][budget]["solved"]}
            for instance in instances
        }
        for budget in CHILD_BUDGETS
    }


def main() -> None:
    runs, instances = read_log()
    solved, unsolved, mixed = split_instances(runs, instances)

    write_seconds_by_budget(path.join(LOG_DIRECTORY, "seconds_by_budget.csv"), runs, solved)
    write_nodes_by_budget(path.join(LOG_DIRECTORY, "nodes_by_budget.csv"), runs, solved)
    write_gap_by_budget(path.join(LOG_DIRECTORY, "gap_by_budget.csv"), runs, unsolved)
    write_mixed_by_budget(path.join(LOG_DIRECTORY, "mixed_by_budget.csv"), runs, mixed)
    write_summary_by_budget(path.join(LOG_DIRECTORY, "summary_by_budget.csv"),
                            runs, solved, unsolved, mixed)
    write_plot_tables(path.join(LOG_DIRECTORY, "plot"), get_plot_runs(runs, instances),
                      str(REFERENCE), True, SHIFTS)
    print("Success!")


if __name__ == "__main__":
    main()
