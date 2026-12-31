import csv
from os import path

import numpy as np

from tuning.helper import get_latest_raw_path, get_shifted_geometric_mean
from tuning.numpy_threshold_experiment import LOG_DIRECTORY, OUTPUT_STEM, TARGET_WINDOW_SIZES

# Run = the raw log row of one (instance, n_closed) pair
# key           value
# instance      instance name
# mean_size     mean window width n_entries / n_customers; nothing is fixed open, so every
#               customer's window has this width and numpy_threshold picks the same form for all
# time_scalar   wall time of the Python-scalar wave loop
# time_numpy    wall time of the numpy wave loop
Run = dict[str, str | int | float]

# upper edges of the mean window width bins of ratio_by_width.csv
WIDTH_BIN_EDGES = [0, 10, 20, 30, 40, 50, 64, 80, 100, 130, 170, 220, 300, 600, float("inf")]
# inf --> never numpy
THRESHOLDS = TARGET_WINDOW_SIZES + [float("inf")]
SHIFT_MILLISECONDS = 10.0


def get_sgm_ratio(times_scalar: np.ndarray, times_numpy: np.ndarray) -> float:
    """returns the shifted geometric mean of times_scalar divided by that of times_numpy"""
    sgm_scalar = get_shifted_geometric_mean((1000.0 * times_scalar).tolist(), SHIFT_MILLISECONDS)
    sgm_numpy = get_shifted_geometric_mean((1000.0 * times_numpy).tolist(), SHIFT_MILLISECONDS)
    return sgm_scalar / sgm_numpy


def read_log(file_path: str) -> list[Run]:
    runs = []
    with open(file_path, newline="") as file:
        for row in csv.DictReader(file):
            runs.append({
                "instance": row["instance"],
                "mean_size": float(row["mean_size"]),
                "time_scalar": float(row["time_scalar"]),
                "time_numpy": float(row["time_numpy"]),
            })
    return runs


def write_ratio_by_width(file_path: str, runs: list[Run]) -> None:
    """writes one row per mean window width bin [lower, upper), empty bins are skipped
        n_runs           number of (instance, n_closed) pairs whose mean width falls in the bin
        sgm_ratio        shifted geometric mean over the bin of time_scalar divided by that of
                         time_numpy (see get_sgm_ratio), > 1 means the numpy loop was faster
        min_ratio        smallest time_scalar / time_numpy in the bin
        max_ratio        largest time_scalar / time_numpy in the bin
        numpy_wins       number of (instance, n_closed) pairs in the bin with
                         time_scalar / time_numpy > 1
    """
    mean_sizes = np.array([run["mean_size"] for run in runs])
    times_scalar = np.array([run["time_scalar"] for run in runs])
    times_numpy = np.array([run["time_numpy"] for run in runs])
    ratios = times_scalar / times_numpy

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["lower", "upper", "n_runs", "sgm_ratio", "min_ratio", "max_ratio",
                         "numpy_wins"])
        for lower, upper in zip(WIDTH_BIN_EDGES[:-1], WIDTH_BIN_EDGES[1:]):
            in_bin = (mean_sizes >= lower) & (mean_sizes < upper)
            if not in_bin.any():
                continue
            bin_ratios = ratios[in_bin]
            writer.writerow([
                lower, upper, int(in_bin.sum()),
                f"{get_sgm_ratio(times_scalar[in_bin], times_numpy[in_bin]):.4f}",
                f"{bin_ratios.min():.4f}", f"{bin_ratios.max():.4f}",
                int((bin_ratios > 1).sum())
            ])


def write_ratio_by_window_size(file_path: str, runs: list[Run]) -> None:
    """writes one row per mean_size that occurs in runs, in ascending order
        n_runs           number of (instance, n_closed) pairs with this mean_size
        sgm_ratio        shifted geometric mean over these runs of time_scalar divided by that of
                         time_numpy (see get_sgm_ratio), > 1 means the numpy loop was faster
        min_ratio        smallest time_scalar / time_numpy of these runs
        max_ratio        largest time_scalar / time_numpy of these runs
        numpy_wins       number of these runs with time_scalar / time_numpy > 1
    """
    mean_sizes = np.array([run["mean_size"] for run in runs])
    times_scalar = np.array([run["time_scalar"] for run in runs])
    times_numpy = np.array([run["time_numpy"] for run in runs])
    ratios = times_scalar / times_numpy

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mean_size", "n_runs", "sgm_ratio", "min_ratio", "max_ratio",
                         "numpy_wins"])
        for size in np.unique(mean_sizes):
            has_size = mean_sizes == size
            size_ratios = ratios[has_size]
            writer.writerow([
                f"{size:g}", size_ratios.size,
                f"{get_sgm_ratio(times_scalar[has_size], times_numpy[has_size]):.4f}",
                f"{size_ratios.min():.4f}", f"{size_ratios.max():.4f}",
                int((size_ratios > 1).sum())
            ])


def write_ratio_by_target_size(file_path: str, runs: list[Run]) -> None:
    """writes the table of the thesis figure, one row per window size in TARGET_WINDOW_SIZES
    that occurs in runs
    """
    mean_sizes = np.array([run["mean_size"] for run in runs])
    times_scalar = np.array([run["time_scalar"] for run in runs])
    times_numpy = np.array([run["time_numpy"] for run in runs])
    ratios = times_scalar / times_numpy

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["window_size", "sgm_ratio", "min_ratio", "max_ratio"])
        for size in TARGET_WINDOW_SIZES:
            has_size = mean_sizes == size
            size_ratios = ratios[has_size]
            if size_ratios.size == 0:
                continue
            writer.writerow([
                size, f"{get_sgm_ratio(times_scalar[has_size], times_numpy[has_size]):.4f}",
                f"{size_ratios.min():.4f}", f"{size_ratios.max():.4f}"
            ])


def write_total_time_by_threshold(file_path: str, runs: list[Run]) -> None:
    """writes one row per numpy_threshold value in THRESHOLDS
        total_seconds          total time of all runs under this threshold
        oracle_seconds         total time of all runs if every run used its faster variant
        percent_above_oracle   100 * (total_seconds / oracle_seconds - 1)
        n_numpy_runs           number of runs that use numpy under this threshold
    """
    mean_sizes = np.array([run["mean_size"] for run in runs])
    times_scalar = np.array([run["time_scalar"] for run in runs])
    times_numpy = np.array([run["time_numpy"] for run in runs])
    oracle = np.minimum(times_scalar, times_numpy).sum()

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["threshold", "total_seconds", "oracle_seconds", "percent_above_oracle",
                         "n_numpy_runs"])
        for threshold in THRESHOLDS:
            picks_numpy = mean_sizes >= threshold
            total = np.where(picks_numpy, times_numpy, times_scalar).sum()
            writer.writerow([
                threshold, f"{total:.3f}", f"{oracle:.3f}",
                f"{100.0 * (total / oracle - 1.0):.3f}", int(picks_numpy.sum()),
            ])


def main() -> None:
    runs = read_log(get_latest_raw_path(LOG_DIRECTORY, OUTPUT_STEM))
    write_ratio_by_width(path.join(LOG_DIRECTORY, "ratio_by_width.csv"), runs)
    write_ratio_by_window_size(path.join(LOG_DIRECTORY, "ratio_by_window_size.csv"), runs)
    write_ratio_by_target_size(path.join(LOG_DIRECTORY, "plot_runtime_ratio.csv"), runs)
    write_total_time_by_threshold(path.join(LOG_DIRECTORY, "total_time_by_threshold.csv"), runs)
    print("Success!")


if __name__ == "__main__":
    main()
