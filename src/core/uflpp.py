import csv
import sys
import os.path as path
import numpy as np


class UFLPP:
    def __init__(
        self,
        open_costs: np.ndarray | list[float],
        serve_costs: np.ndarray | list[list[float]],
        preferences: np.ndarray | list[list[int]],
        name: str | None = None
    ) -> None:
        self.name = name if name is not None else ""
        self.open_costs = np.asarray(open_costs, dtype=np.float64)
        self.serve_costs = np.asarray(serve_costs, dtype=np.float64)
        self.preferences = np.asarray(preferences, dtype=np.int64)
        self.n_facilities = self.open_costs.shape[0]
        self.n_customers = self.serve_costs.shape[0]
        # purely derived from the data above
        # cached so solvers don't have to recompute them every node/iteration
        # fill by calling compute_rank() and compute_base_forced_cost()
        # rank[i, preferences[i, r]] = r
        self.rank = None
        # base_forced_cost[j] = sum of serve costs of the customers who most prefer j
        # if j is open, this sum will always be charged
        self.base_forced_cost = None

    def compute_rank(self) -> None:
        self.rank = np.empty_like(self.preferences)
        customer_indices = np.arange(self.n_customers)[:, None]
        rank_indices = np.arange(self.n_facilities)[None, :]
        self.rank[customer_indices, self.preferences] = rank_indices

    def compute_base_forced_cost(self) -> None:
        favorite_facs = self.preferences[:, 0]
        rows = np.arange(self.n_customers)
        self.base_forced_cost = np.zeros(self.n_facilities, dtype=np.float64)
        np.add.at(self.base_forced_cost, favorite_facs, self.serve_costs[rows, favorite_facs])

    def copy(self) -> "UFLPP":
        new_instance = UFLPP(self.open_costs.copy(), self.serve_costs.copy(),
                             self.preferences.copy(), self.name)
        # the caches may not have been computed yet
        if self.rank is not None:
            new_instance.rank = self.rank.copy()
        if self.base_forced_cost is not None:
            new_instance.base_forced_cost = self.base_forced_cost.copy()
        return new_instance

    @classmethod
    def read_from_file(cls, file_path: str) -> "UFLPP":
        with open(file_path, newline="") as file:
            reader = csv.reader(file)

            n_facilities = next(reader)
            if len(n_facilities) != 1:
                print("The number of facilities is not defined correctly!")
                sys.exit()
            n_facilities = int(n_facilities[0])

            n_customers = next(reader)
            if len(n_customers) != 1:
                print("The number of customers is not defined correctly!")
                sys.exit()
            n_customers = int(n_customers[0])

            open_costs_row = next(reader)
            if len(open_costs_row) != n_facilities:
                print("The opening costs are not defined correctly!")
                sys.exit()
            open_costs = np.asarray(open_costs_row, dtype=np.float64)

            serve_costs = np.empty((n_customers, n_facilities), dtype=np.float64)
            for i in range(n_customers):
                try:
                    row = next(reader)
                except StopIteration:
                    print("Serving costs have not been defined for all customers!")
                    sys.exit()
                if len(row) != n_facilities:
                    print(f"The serving costs for customer {i} are not defined correctly!")
                    sys.exit()
                serve_costs[i] = np.asarray(row, dtype=np.float64)

            preferences = np.empty((n_customers, n_facilities), dtype=np.int64)
            for i in range(n_customers):
                try:
                    row = next(reader)
                except StopIteration:
                    print("Preferences have not been defined for all customers!")
                    sys.exit()
                if len(row) != n_facilities:
                    print(f"The preferences for customer {i} are not defined correctly!")
                    sys.exit()
                preferences[i] = np.asarray(row, dtype=np.int64)

            for row in reader:
                # trailing empty lines are tolerated
                if row:
                    print("More rows have been defined than expected!")
                    sys.exit()

        name = path.splitext(path.basename(file_path))[0]
        return UFLPP(open_costs, serve_costs, preferences, name)

    def compute_assignments(self, is_open: np.ndarray) -> np.ndarray:
        """returns the feasible assignments given a set of open facilities, -1 if none exists"""
        if not is_open.any():
            return np.full(self.n_customers, -1, dtype=np.int64)
        rows = np.arange(self.n_customers)
        favorite_open_rank = np.argmax(is_open[self.preferences], axis=1)
        return self.preferences[rows, favorite_open_rank]

    def get_total_cost(self, is_open: np.ndarray, assignments: np.ndarray | None = None) -> float:
        if not is_open.any():
            return float("inf")
        if assignments is None:
            assignments = self.compute_assignments(is_open)
        rows = np.arange(self.n_customers)
        open_cost = float(self.open_costs[is_open].sum())
        serve_cost = float(self.serve_costs[rows, assignments].sum())
        return open_cost + serve_cost

    def convert_to_solution(self, is_open: np.ndarray) -> "Solution":
        assignments = self.compute_assignments(is_open)
        cost = self.get_total_cost(is_open, assignments)
        return Solution(np.flatnonzero(is_open).tolist(), assignments.tolist(), cost)


class Solution:
    def __init__(
        self,
        openings: list[int],
        # the second type is for a solution of the LR
        assignments: list[int] | list[list[int]] | None,
        value: float
    ) -> None:
        self.openings = openings
        self.assignments = assignments
        self.value = value
