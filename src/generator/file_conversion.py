from os import path
import os
import csv
import random
import math
import numpy as np
from generator.rojeski_revelle_instance import generate_and_write_rojeski_revelle_instance
from generator.toregas_et_al_instance import generate_and_write_toregas_instance


DIRECTORY = path.join(path.dirname(__file__), "../../instances/")

def generate_random_preferences(
    n_customers: int,
    n_facilities: int,
    seed: int | None = None
) -> list[list[int]]:
    random.seed(seed)
    preferences = []
    for _ in range(n_customers):
        row = list(range(n_facilities))
        random.shuffle(row)
        preferences.append(row)
    return preferences

def generate_closest_assignments_preferences(serve_costs: list[list]) -> list[list[int]]:
    preferences = []
    for row in serve_costs:
        costs = [float(c) for c in row]
        preferences.append(sorted(range(len(costs)), key=lambda j: costs[j]))
    return preferences

def generate_perturbed_closest_assignments_preferences(
        serve_costs: list[list],
        seed: int | None = None
) -> list[list[int]]:
    random.seed(seed)
    preferences = []
    for row in serve_costs:
        costs = [float(c) for c in row]
        perturbed_cost = get_pertubed_costs(costs)
        preferences.append(sorted(range(len(costs)), key=lambda j: perturbed_cost[j]))
    return preferences

def get_pertubed_costs(costs: list[float]) -> list[float]:
    min_cost = min(costs)
    max_cost = max(costs)
    span = max_cost - min_cost
    perturbed = []
    for c in costs:
        u = random.uniform(0, 1)
        if span == 0:
            perturbed.append(u)
        elif u <= (c - min_cost) / span:
            perturbed.append(min_cost + math.sqrt(span * (c - min_cost) * u))
        else:
            perturbed.append(max_cost - math.sqrt(span * (max_cost - c) * (1 - u)))
    return perturbed

def convert_beasly_to_csv(file_path: str, new_path: str) -> None:
    data: list[list[str]] = []
    with open(file_path) as file:
        for i, line in enumerate(file):
            line_list = line.split()
            data.append(line_list)

    n_facilities = int(data[0][0])
    n_customers = int(data[0][1])
    open_costs = [data[i+1][1] for i in range(n_facilities)]
    serve_costs = []

    n_lines = 1 + n_facilities + n_customers + (n_customers * int((n_facilities / 7) + 1))
    current_costs = []
    for i in range(n_facilities+2, n_lines):
        if "." in data[i][0] or i == n_lines - 1:
            current_costs.extend(data[i])

        if "." not in data[i][0] or i == n_lines - 1:
            serve_costs.append(current_costs)
            current_costs = []
            continue

    preferences = generate_perturbed_closest_assignments_preferences(serve_costs, 0)

    with open(new_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerows([[n_facilities], [n_customers], open_costs])
        writer.writerows(serve_costs)
        writer.writerows(preferences)

def convert_avella_and_boccia_to_csv(file_path: str, new_path: str) -> None:
    with open(file_path) as file:
        lines = file.readlines()

    lines = [line.split() for line in lines if line.strip()]
    elements = [x for line in lines for x in line]

    n_facilities = int(elements.pop(0))
    n_customers = int(elements.pop(0))
    demands = [int(d) for d in elements[:n_customers]]
    del elements[:n_customers]
    # throw away facility capacity
    del elements[:n_facilities]
    open_costs = elements[:n_facilities]
    del elements[:n_facilities]

    serve_costs = []
    for _ in range(n_facilities):
        serve_costs.append(elements[:n_customers])
        del elements[:n_customers]

    transposed = [[0] * n_facilities for _ in range(n_customers)]
    for i in range(n_facilities):
        for j in range(n_customers):
            # the original file has serving costs per unit of demand
            # a customer is always served completely, so we need to multiply by the demand
            transposed[j][i] = round(demands[j] * float(serve_costs[i][j]), 6)

    preferences = generate_perturbed_closest_assignments_preferences(transposed, 0)

    with open(new_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerows([[n_facilities], [n_customers], open_costs])
        writer.writerows(transposed)
        writer.writerows(preferences)

def generate_and_write_UFLPP_instances(
    file_path: str,
    n_customers: int,
    n_facilities: int,
    seed: int | None
) -> None:
    np.random.seed(seed)
    customers = np.random.uniform(0, 1, (n_customers, 2))
    facilities = np.random.uniform(0, 1, (n_facilities, 2))
    capacities = np.random.uniform(10, 160, (n_facilities))
    open_costs = (
        np.random.uniform(0, 90, (n_facilities))
        + np.random.uniform(100, 110, (n_facilities)) * np.sqrt(capacities)
    )
    demands = np.random.uniform(5, 35, (n_customers,))
    differences = customers[:, None, :] - facilities[None, :, :]
    serve_costs = np.sqrt((differences**2).sum(axis=2)) * 10 * demands[:, None]

    preferences = generate_perturbed_closest_assignments_preferences(serve_costs, 0)

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerows([[n_facilities], [n_customers], open_costs])
        writer.writerows(serve_costs)
        writer.writerows(preferences)

def generate_and_write_hp_instance(
    file_path: str,
    n_vertices: int,
    fixed_cost: float | None = None,
    seed: int | None = None
) -> None:
    np.random.seed(seed)
    coords = np.random.uniform(0, 100, (n_vertices, 2))
    differences = coords[:, None, :] - coords[None, :, :]
    transport = np.sqrt((differences**2).sum(axis=2))

    w = np.random.uniform(1, 20, (n_vertices,))
    demand = w[:, None] * np.exp(-0.01 * transport)
    price = np.random.uniform(30, 70, (n_vertices,))
    marginal_cost = np.random.uniform(10, 30, (n_vertices,))
    if fixed_cost is None:
        open_costs = np.random.uniform(50, 150, (n_vertices,))
    else:
        open_costs = np.full(n_vertices, float(fixed_cost))

    margin = np.maximum(price - marginal_cost, 0.0)
    profit = margin[None, :] * demand
    serve_costs = profit.max(axis=1, keepdims=True) - profit

    delivered_price = price[None, :] + transport
    preferences = np.argsort(delivered_price, axis=1, kind="stable").astype(np.int64)

    open_costs = [f"{v:.2f}" for v in open_costs]
    serve_costs = [[f"{v:.2f}" for v in row] for row in serve_costs]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([n_vertices])
        writer.writerow([n_vertices])
        writer.writerow(open_costs)
        writer.writerows(serve_costs)
        writer.writerows(preferences)

def generate_and_write_hp_dataset_group_1() -> None:
    instances = {
        10: [10, 50, 100, 250, None],
        20: [10, 50, 100, 200, 500, None],
        30: [10, 50, 100, 200, 500, 700, None],
        40: [10, 50, 100, 200, 500, 1000, None],
        50: [10, 50, 100, 200, 500, 1000, 1250, None],
        60: [10, 50, 100, 200, 500, 1000, None],
        70: [10, 50, 100, 200, 500, 1000, 1250, None],
        80: [10, 50, 100, 200, 500, 1000, None],
        90: [10, 50, 100, 200, 500, 1000, 2000, None],
        100: [10, 50, 100, 200, 500, 1000, 2000, 2500, None]
    }
    for n_vertices, fixed_costs in instances.items():
        for cost in fixed_costs:
            file_path = path.join(DIRECTORY, f"hanjoul_peeters/group_1/{n_vertices}_{cost}.csv")
            generate_and_write_hp_instance(file_path, n_vertices, cost, 0)

def generate_and_write_hp_dataset_group_2() -> None:
    mus = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 50.0]
    for mu in mus:
        file_path = path.join(DIRECTORY, f"hanjoul_peeters/group_2/{mu}.csv")
        generate_and_write_rojeski_revelle_instance(file_path, mu)

def generate_and_write_hp_dataset_group_3() -> None:
    thetas = [0, 50, 100, 150, 200, 450]
    fixed_costs = [
        10, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275,
        300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 1250, 1500
    ]
    for theta in thetas:
        for cost in fixed_costs:
            file_path = path.join(DIRECTORY, f"hanjoul_peeters/group_3/{theta}_{cost}.csv")
            generate_and_write_toregas_instance(file_path, theta, cost)

def convert_all_beasley_instances() -> None:
    original_directory = path.join(DIRECTORY, "original_data/or_library/")
    new_directory = path.join(DIRECTORY, "or_library/")
    with os.scandir(original_directory) as iterator:
        file_names = [entry.name for entry in iterator if entry.is_file()]
    for file_name in file_names:
        original_path = path.join(original_directory, file_name)
        new_path = path.join(new_directory, file_name[:-4] + ".csv")
        convert_beasly_to_csv(original_path, new_path)

def convert_all_avella_and_boccia_instances() -> None:
    for folder in ["data_set_300/", "data_set_500/", "data_set_700/", "data_set_1000/"]:
        original_directory = path.join(DIRECTORY, f"original_data/avella_boccia/{folder}")
        new_directory = path.join(DIRECTORY, f"avella_boccia/{folder}")
        with os.scandir(original_directory) as iterator:
            file_names = [entry.name for entry in iterator if entry.is_file() and entry.name[-3:]=="plc"]
        for file_name in file_names:
            original_path = path.join(original_directory, file_name)
            new_path = path.join(new_directory, file_name[:-4] + ".csv")
            convert_avella_and_boccia_to_csv(original_path, new_path)

def main() -> None:
    generate_and_write_hp_dataset_group_1()
    generate_and_write_hp_dataset_group_2()
    generate_and_write_hp_dataset_group_3()
    convert_all_beasley_instances()
    convert_all_avella_and_boccia_instances()

if __name__ == "__main__":
    main()
