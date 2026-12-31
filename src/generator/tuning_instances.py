import os
from os import path
import time

from generator.file_conversion import generate_and_write_UFLPP_instances
from tuning.helper import TUNING_INSTANCES_DIRECTORY


# (n_facilities, n_customers)
SIZES = [
    # n_facilities == n_customers
    (50, 50),
    (100, 100),
    (200, 200),
    (300, 300),
    (500, 500),
    (700, 700),
    (1000, 1000),
    # n_facilities << n_customers
    (50, 200),
    (100, 500),
    (300, 1000),
    # n_facilities >> n_customers
    (200, 50),
    (500, 100),
    (1000, 300)
]
INSTANCES_PER_SIZE = 2


def generate_tuning_instances() -> None:
    os.makedirs(TUNING_INSTANCES_DIRECTORY, exist_ok=True)
    for n_facilities, n_customers in SIZES:
        for seed in range(INSTANCES_PER_SIZE):
            file_name = f"u{n_facilities}x{n_customers}_{seed}.csv"
            file_path = path.join(TUNING_INSTANCES_DIRECTORY, file_name)
            if path.exists(file_path):
                continue
            generate_and_write_UFLPP_instances(file_path, n_customers, n_facilities, seed)


if __name__ == "__main__":
    generate_tuning_instances()
