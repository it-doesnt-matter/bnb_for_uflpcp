import sys
import time
import json
from os import makedirs, path

# the memory is read from /proc, which only exists on linux
# on any other platform the logs contain null for the memory values
IS_LINUX = sys.platform == "linux"


def reset_peak_memory() -> None:
    """resets VmHWM of this process to its current VmRSS, does nothing if not on linux"""
    if not IS_LINUX:
        return
    with open("/proc/self/clear_refs", "w") as file:
        file.write("5")


def get_memory_status(key: str) -> float | None:
    """returns the entry key ("VmHWM" or "VmRSS") of /proc/self/status in MiB or None if not on linux"""
    if not IS_LINUX:
        return None
    with open("/proc/self/status") as file:
        for line in file:
            if line.startswith(key + ":"):
                return round(int(line.split()[1]) / 1024, 3)
    raise KeyError(key)


class Logger:
    def __init__(self, first_section_name: str) -> None:
        # VmHWM is a high-water mark over the whole process, without the reset
        # a solve would inherit the peak of every earlier solve in the same process
        reset_peak_memory()
        self.start_memory = get_memory_status("VmRSS")
        self.start_time = time.perf_counter()
        self.current_section = first_section_name
        self.current_section_start_time = self.start_time
        self.section_times = {}
        self.bounds = {"lower_bounds": [], "upper_bounds": []}
        self.other_data = {}

    def start_new_section(self, new_section_name: str) -> None:
        section_finish_time = time.perf_counter()
        self.section_times[self.current_section] = (
            self.section_times.get(self.current_section, 0.0)
            + section_finish_time
            - self.current_section_start_time
        )
        self.current_section = new_section_name
        self.current_section_start_time = section_finish_time

    def register_lower_bound(self, value: float) -> None:
        self.bounds["lower_bounds"].append({
            "value": value,
            "time": round(time.perf_counter() - self.start_time, 5)
        })

    def register_upper_bound(self, value: float) -> None:
        self.bounds["upper_bounds"].append({
            "value": value,
            "time": round(time.perf_counter() - self.start_time, 5)
        })

    def register_key_value_pair(self, key: str, value: str | int | float | bool | dict) -> None:
        self.other_data[key] = value

    def register_peak_memory(self) -> None:
        self.other_data["start memory (MiB)"] = self.start_memory
        self.other_data["peak memory (MiB)"] = get_memory_status("VmHWM")

    def write_as_json(self, file_path: str) -> None:
        data_to_write = {"times": self.section_times, **self.other_data, "bounds": self.bounds}
        makedirs(path.dirname(path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w") as file:
            json.dump(data_to_write, file, indent=2)
