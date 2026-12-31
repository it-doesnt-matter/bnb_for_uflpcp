import csv
import glob
import os
import os.path as path
import sys

import numpy as np

from core.uflpp import UFLPP

ROOT_DIRECTORY = path.join(path.dirname(__file__), "..", "..")
TUNING_INSTANCES_DIRECTORY = path.join(ROOT_DIRECTORY, "instances", "tuning")
RESULTS_DIRECTORY = path.join(ROOT_DIRECTORY, "results")
# tuning instance sizes for which the LP relaxation is computed
LP_SIZES = {(50, 50), (100, 100), (200, 200),
            (50, 200), (200, 50), (100, 500), (500, 100)}
# multiplier_initialization_type values used by core.lr_bnb.get_initial_multipliers
MULTIPLIER_SEEDS = {"lp_duals": 0, "min_c": 1, "max_c": 2}

# PlotRun = what the thesis figure of a BnB tuning experiment shows of one run
# key        value
# seconds    wall time of the run
# nodes      number of BnB nodes for which the lower bound was computed
# gap        remaining gap in percent
# solved     optimality was proven within the time limit
PlotRun = dict[str, float | int | bool]
# PlotRuns[setting][instance] = PlotRun, the settings in the order of the rows of the figure
PlotRuns = dict[str, dict[str, PlotRun]]


def get_latest_raw_path(log_directory: str, stem: str) -> str:
    """returns the most recently modified {stem}_*.csv in log_directory, exits if there is none"""
    matches = glob.glob(path.join(log_directory, f"{stem}_*.csv"))
    if not matches:
        print(f"No file in {log_directory} matches {stem}_*.csv")
        sys.exit()
    return max(matches, key=path.getmtime)


def get_shifted_geometric_mean(values: list[float], shift: float) -> float:
    """returns the geometric mean of the values plus shift, minus shift"""
    return float(np.exp(np.mean(np.log(np.asarray(values) + shift))) - shift)


def write_plot_tables(
    file_stem: str, plot_runs: PlotRuns, reference: str, has_reference_row: bool,
    shifts: dict[str, float]
) -> None:
    """writes the three tables of the thesis figure of a BnB tuning experiment
    every value compares a setting with the setting reference
    {file_stem}_solved.csv      one row per (setting, instance every setting solved) pair
        seconds_ratio           seconds divided by the seconds of reference
        solved_node_ratio       nodes divided by the nodes of reference
    {file_stem}_unsolved.csv    one row per (setting, instance no setting solved) pair
        gap_difference          gap minus the gap of reference (percentage points)
        unsolved_node_ratio     nodes divided by the nodes of reference
    {file_stem}_summary.csv     one row per setting
        the four columns above  the same comparison of the shifted geometric means over the
                                instances, with the shifts "seconds", "nodes" and "gap"
        solved_count            number of instances the setting solved
        reference_solved_count  number of instances reference solved
    the column row holds the position of the setting in plot_runs, starting at 0
    has_reference_row = False leaves reference out of all three tables
    """
    settings = list(plot_runs)
    instances = list(plot_runs[reference])
    solved = [instance for instance in instances
              if all(plot_runs[setting][instance]["solved"] for setting in settings)]
    unsolved = [instance for instance in instances
                if not any(plot_runs[setting][instance]["solved"] for setting in settings)]
    row_settings = [setting for setting in settings if has_reference_row or setting != reference]

    with open(f"{file_stem}_solved.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "setting", "instance", "seconds_ratio", "solved_node_ratio"])
        for row, setting in enumerate(row_settings):
            for instance in solved:
                run, reference_run = plot_runs[setting][instance], plot_runs[reference][instance]
                writer.writerow([row, setting, instance,
                                 f"{run['seconds'] / reference_run['seconds']:.4f}",
                                 f"{run['nodes'] / reference_run['nodes']:.4f}"])

    with open(f"{file_stem}_unsolved.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "setting", "instance", "gap_difference", "unsolved_node_ratio"])
        for row, setting in enumerate(row_settings):
            for instance in unsolved:
                run, reference_run = plot_runs[setting][instance], plot_runs[reference][instance]
                writer.writerow([row, setting, instance,
                                 f"{run['gap'] - reference_run['gap']:.4f}",
                                 f"{run['nodes'] / reference_run['nodes']:.4f}"])

    sgms = {}
    for setting in settings:
        setting_runs = plot_runs[setting]
        sgms[setting] = {"seconds": float("nan"), "solved_nodes": float("nan"),
                         "gap": float("nan"), "unsolved_nodes": float("nan")}
        if solved:
            sgms[setting]["seconds"] = get_shifted_geometric_mean(
                [setting_runs[instance]["seconds"] for instance in solved], shifts["seconds"])
            sgms[setting]["solved_nodes"] = get_shifted_geometric_mean(
                [setting_runs[instance]["nodes"] for instance in solved], shifts["nodes"])
        if unsolved:
            sgms[setting]["gap"] = get_shifted_geometric_mean(
                [setting_runs[instance]["gap"] for instance in unsolved], shifts["gap"])
            sgms[setting]["unsolved_nodes"] = get_shifted_geometric_mean(
                [setting_runs[instance]["nodes"] for instance in unsolved], shifts["nodes"])

    reference_solved_count = sum(run["solved"] for run in plot_runs[reference].values())
    with open(f"{file_stem}_summary.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "setting", "seconds_ratio", "solved_node_ratio", "gap_difference",
                         "unsolved_node_ratio", "solved_count", "reference_solved_count"])
        for row, setting in enumerate(row_settings):
            solved_count = sum(run["solved"] for run in plot_runs[setting].values())
            writer.writerow([
                row, setting,
                f"{sgms[setting]['seconds'] / sgms[reference]['seconds']:.4f}",
                f"{sgms[setting]['solved_nodes'] / sgms[reference]['solved_nodes']:.4f}",
                f"{sgms[setting]['gap'] - sgms[reference]['gap']:.4f}",
                f"{sgms[setting]['unsolved_nodes'] / sgms[reference]['unsolved_nodes']:.4f}",
                solved_count, reference_solved_count
            ])


def load_problems_from_folder(folder_path: str) -> list[UFLPP]:
    file_paths = [path.join(folder_path, name) for name in os.listdir(folder_path)
                  if name.endswith(".csv")]
    file_paths = sorted(file_paths, key=path.getsize)

    problems = []
    for file_path in file_paths:
        problem = UFLPP.read_from_file(file_path)
        problem.compute_rank()
        problem.compute_base_forced_cost()
        problems.append(problem)
    return problems
