import csv
import sys
import time
from os import makedirs, path

import numpy as np

from core.donation_dual import DonationDual
from tuning.helper import load_problems_from_folder, TUNING_INSTANCES_DIRECTORY, RESULTS_DIRECTORY

# window widths to time both forms of the wave loop on
# dense around the scalar/numpy crossover, sparse in the regions one method clearly wins
TARGET_WINDOW_SIZES = [4, 8, 16, 24, 32, 48, 56, 64, 72, 80, 88, 96, 112, 128, 192, 256]
RANDOM_SEED = 0

LOG_DIRECTORY = path.join(RESULTS_DIRECTORY, "tuning", "numpy_threshold")
OUTPUT_STEM = "raw_log_nth"
CSV_COLUMNS = ["instance", "n_facilities", "n_customers", "n_closed", "seed",
               "mean_size", "n_entries", "time_scalar", "time_numpy", "ratio", "lower_bound"]

def get_closed_counts(n_facilities: int) -> list[int]:
    """returns the number of facilities to fix closed so that
    every window holds exactly one TARGET_WINDOW_SIZES entry

    sizes that are not below n_facilities are skipped, so at least one facility is always closed
    """
    counts = []
    for size in TARGET_WINDOW_SIZES:
        if size < n_facilities:
            counts.append(n_facilities - size)
    return counts


def get_random_closed(n_facilities: int, n_closed: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    is_closed = np.zeros(n_facilities, dtype=bool)
    is_closed[rng.choice(n_facilities, size=n_closed, replace=False)] = True
    return is_closed


def get_cold_start(engine: DonationDual, is_closed: np.ndarray) -> tuple:
    """returns the arguments of engine.ascend for a node with is_closed fixed closed
    and nothing fixed open, cold started as in DonationDual.solve

    with nothing open no customer has an anchor, so every window holds the same
    free facilities and is non-empty
    """
    is_open = np.zeros(engine.problem.n_facilities, dtype=bool)
    window_sizes, window_starts, window_costs, window_facilities, claim_cap, _ = (
        engine.get_windows(is_open, is_closed)
    )
    has_window = window_sizes > 0
    favorite_facilities = window_facilities[window_starts[:-1]].astype(np.int64)
    claims = np.minimum(np.minimum.reduceat(window_costs, window_starts[:-1]), claim_cap)
    donations = np.zeros(engine.problem.n_customers)
    effective_costs = window_costs.astype(np.float64, copy=True)
    slacks = engine.problem.open_costs.astype(np.float64, copy=True)
    return (window_starts, window_costs, window_facilities, claim_cap, has_window,
            favorite_facilities, claims, donations, effective_costs, slacks,
            0.0, float(claims.sum()), float("inf"))


def timed_ascend(
    engine: DonationDual, is_closed: np.ndarray, threshold: float
) -> tuple[float, np.ndarray]:
    # ascend writes into claims and donations, so every call gets a fresh cold start
    arguments = get_cold_start(engine, is_closed)
    start = time.perf_counter()
    claims = engine.ascend(*arguments, numpy_threshold=threshold)[1]
    run_time = time.perf_counter() - start
    return run_time, claims


def main() -> None:
    makedirs(LOG_DIRECTORY, exist_ok=True)
    stamp = time.strftime("%m_%d_%H_%M")
    file_path = path.join(LOG_DIRECTORY, f"{OUTPUT_STEM}_{stamp}.csv")
    problems = load_problems_from_folder(TUNING_INSTANCES_DIRECTORY)

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)

        for problem in problems:
            engine = DonationDual(problem)
            for n_closed in get_closed_counts(problem.n_facilities):
                is_closed = get_random_closed(problem.n_facilities, n_closed, RANDOM_SEED)
                window_size = problem.n_facilities - n_closed
                n_entries = window_size * problem.n_customers
                time_scalar, claims_scalar = timed_ascend(engine, is_closed, float("inf"))
                time_numpy, claims_numpy = timed_ascend(engine, is_closed, 0)
                if not np.array_equal(claims_scalar, claims_numpy):
                    print(f"two different solutions found on {problem.name} with n_closed={n_closed} "
                          f"and seed={RANDOM_SEED}: {claims_scalar.sum()} != {claims_numpy.sum()}!")
                    sys.exit()

                writer.writerow([
                    problem.name, problem.n_facilities, problem.n_customers,
                    n_closed, RANDOM_SEED, window_size, n_entries,
                    f"{time_scalar:.6f}", f"{time_numpy:.6f}",
                    f"{time_scalar / time_numpy:.4f}", f"{claims_scalar.sum():.6f}",
                ])
                file.flush()
                print(f"finished {problem.name} with {n_closed}")


if __name__ == "__main__":
    main()
