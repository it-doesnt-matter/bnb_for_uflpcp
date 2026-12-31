import numpy as np


class Fixations:
    def __init__(self, is_open: np.ndarray, is_closed: np.ndarray) -> None:
        self.is_open = is_open
        self.is_closed = is_closed
        self.is_free = ~ (self.is_open | self.is_closed)
        self.n_fixed = int(self.is_open.sum() + self.is_closed.sum())

    @classmethod
    def none_fixed(cls, n: int) -> "Fixations":
        return cls(np.zeros(n, dtype=bool), np.zeros(n, dtype=bool))

    def open(self, facility: int) -> None:
        if self.is_free[facility]:
            self.n_fixed += 1
            self.is_open[facility] = True
            self.is_free[facility] = False

    def close(self, facility: int) -> None:
        if self.is_free[facility]:
            self.n_fixed += 1
            self.is_closed[facility] = True
            self.is_free[facility] = False

    def copy(self) -> "Fixations":
        return Fixations(self.is_open.copy(), self.is_closed.copy())
