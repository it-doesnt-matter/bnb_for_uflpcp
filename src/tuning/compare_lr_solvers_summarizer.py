import csv
import sys
from collections import defaultdict
from os import path

import numpy as np
from scipy.stats import wilcoxon

from tuning.compare_lr_solvers_experiment import (LOG_DIRECTORY, MAX_ITERATIONS,
                                                  OUTPUT_STEM, STEP_VALUES)
from tuning.helper import MULTIPLIER_SEEDS, get_latest_raw_path, get_shifted_geometric_mean

STATISTICS = ["lower_quartile", "median", "upper_quartile"]
RATIO_STATISTICS = ["sgm_ratio", "lower_quartile", "upper_quartile"]
GAP_SHIFT = 1.0
# settings as text, formatted the way compare_lr_solvers writes them into the log
SETTINGS = {"SO": [f"{step:g}" for step in STEP_VALUES],
            "VA": [f"{step:g}" for step in STEP_VALUES]}
ROOT_ITERATIONS = 1500
# write_gap_ratios_per_iteration writes every PLOT_ITERATION_STEP-th iteration
PLOT_ITERATION_STEP = 2
# for VA from min_c the gap integrals of f = 0.05 and f = 0.1 agree to two decimals
# of the two the thesis uses f = 0.1, which has the smaller gap after 1000 iterations
TIE_BREAKS = {("min_c", "VA"): "0.1"}

# Series[iteration] = Lagrangean lower bound (in Bounds) or elapsed seconds (in Times)
Series = dict[int, float]
# Bounds[instance][seed][method][setting] = Series
Bounds = dict[str, dict[str, dict[str, dict[str, Series]]]]
# Times[instance][seed][method][setting] = Series
Times = dict[str, dict[str, dict[str, dict[str, Series]]]]
# UpperBounds[instance] = upper bound, the same for every run on the instance
UpperBounds = dict[str, float]
# Integrals[instance][seed][method][setting] = gap integral of the run
Integrals = dict[str, dict[str, dict[str, dict[str, float]]]]
# BestSettings[seed][method] = setting that represents the method, see get_best_settings
BestSettings = dict[str, dict[str, str]]


def read_log() -> tuple[Bounds, Times, UpperBounds]:
    file_path = get_latest_raw_path(LOG_DIRECTORY, OUTPUT_STEM)
    bounds = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))
    times = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))
    upper_bounds = {}
    with open(file_path, newline="") as file:
        for row in csv.DictReader(file):
            instance = row["instance"]
            seed = row["seed"]
            method = row["method"]
            setting = row["setting"]
            bounds[instance][seed][method][setting][int(row["k"])] = float(row["lr_incumbent"])
            times[instance][seed][method][setting][int(row["k"])] = float(row["elapsed"])
            upper_bounds[instance] = float(row["upper_bound"])
    return bounds, times, upper_bounds


def get_configurations() -> list[tuple[str, str, str]]:
    configurations = []
    for seed in MULTIPLIER_SEEDS:
        for method, settings in SETTINGS.items():
            for setting in settings:
                configurations.append((seed, method, setting))
    return configurations


def get_percentages(
    bounds: Bounds,
    upper_bounds: UpperBounds,
    seed: str,
    method: str,
    setting: str,
    iteration: int
) -> list[float]:
    """returns the bounds at the given iteration as a percentage of the upper bound"""
    percentages = []
    for instance, instance_bounds in bounds.items():
        bound = instance_bounds[seed][method][setting][iteration]
        percentages.append(100.0 * bound / upper_bounds[instance])
    return percentages


def get_gap_ratios(
    bounds: Bounds,
    upper_bounds: UpperBounds,
    seed: str,
    best_settings: BestSettings,
    iteration: int
) -> tuple[float, float, float]:
    """compares the gaps of VA and SO at the given iteration, each method at its best setting
    the gap of a run is 100 minus its bound as a percentage of the upper bound
    returns the statistics in the order of RATIO_STATISTICS
    """
    gaps = {}
    for method in SETTINGS:
        percentages = get_percentages(bounds, upper_bounds, seed, method,
                                      best_settings[seed][method], iteration)
        gaps[method] = 100.0 - np.array(percentages)

    sgm_ratio = (get_shifted_geometric_mean(list(gaps["VA"]), GAP_SHIFT)
                 / get_shifted_geometric_mean(list(gaps["SO"]), GAP_SHIFT))
    lower_quartile, upper_quartile = np.percentile(gaps["VA"] / gaps["SO"], [25, 75])
    return sgm_ratio, float(lower_quartile), float(upper_quartile)


def write_quartiles_per_iteration(
    file_path: str,
    bounds: Bounds,
    upper_bounds: UpperBounds,
    best_settings: BestSettings
) -> None:
    """writes one row per iteration"""
    header = ["iteration"]
    for seed, method, setting in get_configurations():
        for statistic in STATISTICS:
            header.append(f"{seed}_{method}_{setting}_{statistic}")
    for seed in MULTIPLIER_SEEDS:
        for statistic in RATIO_STATISTICS:
            header.append(f"{seed}_VA_{best_settings[seed]['VA']}_vs_SO_"
                          f"{best_settings[seed]['SO']}_{statistic}")

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for iteration in range(MAX_ITERATIONS):
            row = [iteration]
            for seed, method, setting in get_configurations():
                percentages = get_percentages(bounds, upper_bounds, seed, method, setting, iteration)
                for value in np.percentile(percentages, [25, 50, 75]):
                    row.append(f"{value:.4f}")
            for seed in MULTIPLIER_SEEDS:
                for value in get_gap_ratios(bounds, upper_bounds, seed, best_settings, iteration):
                    row.append(f"{value:.4f}")
            writer.writerow(row)


def write_gap_ratios_per_iteration(
    file_path: str,
    bounds: Bounds,
    upper_bounds: UpperBounds,
    best_settings: BestSettings
) -> None:
    header = ["iteration"]
    for seed in MULTIPLIER_SEEDS:
        for statistic in RATIO_STATISTICS:
            header.append(f"{seed}_{statistic}")

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for iteration in range(0, MAX_ITERATIONS, PLOT_ITERATION_STEP):
            row = [iteration]
            for seed in MULTIPLIER_SEEDS:
                for value in get_gap_ratios(bounds, upper_bounds, seed, best_settings, iteration):
                    row.append(f"{value:.4f}")
            writer.writerow(row)


def write_final_bounds(file_path: str, bounds: Bounds, upper_bounds: UpperBounds) -> None:
    """writes one row per (method, setting)"""
    header = ["method", "setting"]
    for seed in MULTIPLIER_SEEDS:
        header.append(f"{seed}_median")
        header.append(f"{seed}_minimum")

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for method, settings in SETTINGS.items():
            for setting in settings:
                row = [method, setting]
                for seed in MULTIPLIER_SEEDS:
                    percentages = get_percentages(bounds, upper_bounds, seed, method,
                                                  setting, MAX_ITERATIONS - 1)
                    row.append(f"{np.median(percentages):.2f}")
                    row.append(f"{min(percentages):.2f}")
                writer.writerow(row)


def get_horizons(times: Times) -> dict[str, float]:
    """returns, per instance, the median over all VA runs of the time their first ROOT_ITERATIONS
    iterations took"""
    horizons = {}
    for instance, instance_times in times.items():
        elapsed = [instance_times[seed]["VA"][setting][ROOT_ITERATIONS - 1]
                   for seed in MULTIPLIER_SEEDS for setting in SETTINGS["VA"]]
        horizons[instance] = float(np.median(elapsed))
    return horizons


def get_gap_integral(bounds: Series, times: Series, upper_bound: float, horizon: float) -> float:
    """returns the primal-dual integral divided by the horizon"""
    area = 0.0
    gap = 1.0
    previous_elapsed = 0.0
    for iteration in sorted(times):
        elapsed = times[iteration]
        if elapsed >= horizon:
            break
        area += gap * (elapsed - previous_elapsed)
        gap = min(1.0, (upper_bound - bounds[iteration]) / upper_bound)
        previous_elapsed = elapsed
    area += gap * (horizon - previous_elapsed)
    return area / horizon


def get_gap_integrals(bounds: Bounds, times: Times, upper_bounds: UpperBounds) -> Integrals:
    horizons = get_horizons(times)
    integrals = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for instance, instance_bounds in bounds.items():
        for seed, method, setting in get_configurations():
            integrals[instance][seed][method][setting] = get_gap_integral(
                instance_bounds[seed][method][setting], times[instance][seed][method][setting],
                upper_bounds[instance], horizons[instance]
            )
    return integrals


def get_gap_integral_sgm(gap_integrals: list[float]) -> float:
    return get_shifted_geometric_mean([100.0 * value for value in gap_integrals], GAP_SHIFT)


def write_gap_integrals(file_path: str, integrals: Integrals) -> None:
    """writes one row per (method, setting)"""
    header = ["method", "setting"]
    for seed in MULTIPLIER_SEEDS:
        header.extend([f"{seed}_sgm", f"{seed}_maximum"])

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for method, settings in SETTINGS.items():
            for setting in settings:
                row = [method, setting]
                for seed in MULTIPLIER_SEEDS:
                    values = [integrals[instance][seed][method][setting] for instance in integrals]
                    row.append(f"{get_gap_integral_sgm(values):.2f}")
                    row.append(f"{100.0 * max(values):.2f}")
                writer.writerow(row)


def select_setting(integrals: Integrals, instances: list[str], seed: str, method: str) -> str:
    """returns the setting of method whose gap integrals have the smallest shifted geometric mean"""
    return min(SETTINGS[method], key=lambda setting: get_gap_integral_sgm(
        [integrals[instance][seed][method][setting] for instance in instances]
    ))


def get_best_settings(integrals: Integrals) -> BestSettings:
    """returns the setting select_setting picks over all instances for every seed and method"""
    instances = list(integrals)
    best_settings = {}
    for seed in MULTIPLIER_SEEDS:
        best_settings[seed] = {method: select_setting(integrals, instances, seed, method)
                               for method in SETTINGS}

    for (seed, method), setting in TIE_BREAKS.items():
        picked = best_settings[seed][method]
        sgms = [get_gap_integral_sgm([integrals[instance][seed][method][candidate]
                                      for instance in instances])
                for candidate in (picked, setting)]
        if f"{sgms[0]:.2f}" != f"{sgms[1]:.2f}":
            print(f"{method} from {seed}: {setting} ({sgms[1]:.4f}) does not tie "
                  f"with {picked} ({sgms[0]:.4f})")
            sys.exit()
        best_settings[seed][method] = setting
    return best_settings


def write_wilcoxon_tests(file_path: str, integrals: Integrals) -> None:
    header = ["seed", "SO_settings", "VA_settings", "SO_sgm", "VA_sgm",
              "n_instances", "n_VA_better", "statistic", "p_value"]
    instances = list(integrals)

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for seed in MULTIPLIER_SEEDS:
            chosen_settings = {"SO": set(), "VA": set()}
            values = {"SO": [], "VA": []}
            for instance in instances:
                others = [other for other in instances if other != instance]
                for method in SETTINGS:
                    setting = select_setting(integrals, others, seed, method)
                    chosen_settings[method].add(setting)
                    values[method].append(integrals[instance][seed][method][setting])

            result = wilcoxon(values["SO"], values["VA"], alternative="greater")
            n_va_better = sum(va < so for so, va in zip(values["SO"], values["VA"]))
            writer.writerow([
                seed,
                "/".join(sorted(chosen_settings["SO"], key=float)),
                "/".join(sorted(chosen_settings["VA"], key=float)),
                f"{get_gap_integral_sgm(values['SO']):.2f}",
                f"{get_gap_integral_sgm(values['VA']):.2f}",
                len(instances), n_va_better, f"{result.statistic:g}", f"{result.pvalue:.3g}"
            ])


def main() -> None:
    bounds, times, upper_bounds = read_log()
    integrals = get_gap_integrals(bounds, times, upper_bounds)
    best_settings = get_best_settings(integrals)
    write_quartiles_per_iteration(path.join(LOG_DIRECTORY, "trajectory_percent_of_ub.csv"),
                                  bounds, upper_bounds, best_settings)
    write_gap_ratios_per_iteration(path.join(LOG_DIRECTORY, "plot_gap_ratio.csv"),
                                   bounds, upper_bounds, best_settings)
    write_final_bounds(path.join(LOG_DIRECTORY, "final_bound_by_setting.csv"), bounds, upper_bounds)
    write_gap_integrals(path.join(LOG_DIRECTORY, "gap_integral_by_setting.csv"), integrals)
    write_wilcoxon_tests(path.join(LOG_DIRECTORY, "wilcoxon_so_vs_va.csv"), integrals)
    print("Success!")


if __name__ == "__main__":
    main()
