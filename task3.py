
import os
import time
import threading
import platform

import numpy as np
import psutil
from numba import njit

STUDENT_ID = 230103120
ITERATIONS = 50_000_000


# Unpadded: all counters are next to each other
@njit(nogil=True)
def increment_shared(shared_counts, index, iterations):
    for _ in range(iterations):
        shared_counts[index] += 1


# Local: update a private variable first
@njit(nogil=True)
def increment_local(shared_counts, index, iterations):
    local_count = 0

    for _ in range(iterations):
        local_count += 1

    shared_counts[index] = local_count


def benchmark(num_threads, use_local):
    shared_counts = np.zeros(
        num_threads, dtype=np.int64
    )

    barrier = threading.Barrier(num_threads + 1)
    workers = []

    target = (
        increment_local if use_local
        else increment_shared
    )

    def worker(index):
        barrier.wait()
        target(shared_counts, index, ITERATIONS)

    for i in range(num_threads):
        thread = threading.Thread(
            target=worker, args=(i,)
        )
        workers.append(thread)
        thread.start()

    start = time.perf_counter()
    barrier.wait()

    for thread in workers:
        thread.join()

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    expected = num_threads * ITERATIONS
    actual = int(np.sum(shared_counts))

    if actual != expected:
        raise RuntimeError(
            f"Incorrect result: {actual} != {expected}"
        )

    return elapsed_ms, actual


def main():
    physical_cores = psutil.cpu_count(logical=False)

    if physical_cores is None:
        raise RuntimeError(
            "Cannot detect physical CPU cores"
        )

    print("===== TASK 3: FALSE SHARING =====")
    print(f"Student ID: {STUDENT_ID}")
    print(f"OS: {platform.platform()}")
    print(f"CPU: {platform.processor()}")
    print(f"Physical Cores: {physical_cores}")
    print(f"Logical Cores: {os.cpu_count()}")
    print(f"Threads: {physical_cores}")
    print(f"Iterations per Thread: {ITERATIONS}")

    # Compile Numba functions before timing
    warmup_array = np.zeros(
        physical_cores, dtype=np.int64
    )
    increment_shared(warmup_array, 0, 1)
    increment_local(warmup_array, 0, 1)

    print("\nRunning Unpadded Shared...")
    unpadded_time, unpadded_sum = benchmark(
        physical_cores, use_local=False
    )

    print("Running Local...")
    local_time, local_sum = benchmark(
        physical_cores, use_local=True
    )

    ratio = unpadded_time / local_time

    print("\n===== BENCHMARK RESULTS =====")
    print(
        f"{'Mode':<22}"
        f"{'Wall Time (ms)':<20}"
    )
    print("-" * 42)

    print(
        f"{'Unpadded Shared':<22}"
        f"{unpadded_time:<20.3f}"
    )

    print(
        f"{'Local':<22}"
        f"{local_time:<20.3f}"
    )

    print("\n===== VALIDATION =====")
    print(f"Unpadded Sum: {unpadded_sum}")
    print(f"Local Sum: {local_sum}")
    print(f"Execution Ratio: {ratio:.3f}x")

    if ratio > 1:
        print("Local version was faster.")
    else:
        print("Unpadded version was faster or equal.")


if __name__ == "__main__":
    main()
