
import os
import time
import math
import platform
import statistics

import numpy as np
import numba
from numba import njit, prange

STUDENT_ID = 230103120
N = 30_000_000
ROUNDS = 5


# Kernel A: Memory-bound vector copy
@njit(parallel=True)
def kernel_a(a, b):
    for i in prange(a.size):
        b[i] = a[i]


# Kernel B: Compute-heavy operation
@njit(parallel=True)
def kernel_b(a, b):
    for i in prange(a.size):
        x = a[i]
        b[i] = math.sin(x) * math.cos(x) + math.tan(x)


def benchmark(kernel, a, b, cores):
    numba.set_num_threads(cores)

    # Warm-up before measurements
    kernel(a, b)

    times = []

    for _ in range(ROUNDS):
        start = time.perf_counter()
        kernel(a, b)
        end = time.perf_counter()

        times.append((end - start) * 1000)

    return statistics.median(times)


def test_kernel(name, kernel, a, b, counts):
    print(f"\n===== {name} =====")

    results = []

    for cores in counts:
        elapsed = benchmark(kernel, a, b, cores)
        results.append((cores, elapsed))

    baseline = results[0][1]

    print(
        f"{'Cores':<10}"
        f"{'Wall Time (ms)':<20}"
        f"{'Speedup':<15}"
        f"{'Efficiency':<15}"
    )
    print("-" * 60)

    for cores, elapsed in results:
        speedup = baseline / elapsed
        efficiency = speedup / cores

        print(
            f"{cores:<10}"
            f"{elapsed:<20.3f}"
            f"{speedup:<15.3f}"
            f"{efficiency:<15.3f}"
        )

    return results


def scaling_metrics(results):
    baseline = results[0][1]
    cores, elapsed = results[-1]

    speedup = baseline / elapsed
    efficiency = speedup / cores

    return speedup, efficiency


def main():
    logical_cores = os.cpu_count() or 1

    max_threads = min(
        logical_cores,
        numba.config.NUMBA_NUM_THREADS
    )

    if max_threads < 2:
        raise RuntimeError(
            "At least 2 CPU threads are required."
        )

    counts = list(dict.fromkeys(
        [1, 2, max_threads]
    ))

    print("===== TASK 7: MEMORY VS COMPUTE =====")
    print(f"Student ID: {STUDENT_ID}")
    print(f"OS: {platform.platform()}")
    print(f"CPU: {platform.processor()}")
    print(f"Logical Cores: {logical_cores}")
    print(f"Maximum Benchmark Threads: {max_threads}")
    print(f"Array Size: {N:,}")
    print("Data Type: float64")
    print(f"Benchmark Rounds: {ROUNDS}")

    # Values in [0, 1) avoid tan singularities
    rng = np.random.default_rng(STUDENT_ID)
    a = rng.random(N, dtype=np.float64)
    b = np.empty_like(a)

    # JIT compilation outside measured loops
    small_a = np.array([0.1, 0.2], dtype=np.float64)
    small_b = np.empty_like(small_a)

    numba.set_num_threads(1)
    kernel_a(small_a, small_b)
    kernel_b(small_a, small_b)

    results_a = test_kernel(
        "KERNEL A: MEMORY-BOUND",
        kernel_a, a, b, counts
    )

    # Validate copy kernel
    if not np.array_equal(a, b):
        raise RuntimeError(
            "Kernel A validation failed."
        )

    results_b = test_kernel(
        "KERNEL B: COMPUTE-BOUND",
        kernel_b, a, b, counts
    )

    # Validate compute kernel at sample indices
    indices = [0, N // 2, N - 1]

    for i in indices:
        x = float(a[i])
        expected = (
            math.sin(x) * math.cos(x) + math.tan(x)
        )

        if not math.isclose(
            float(b[i]), expected,
            rel_tol=1e-10,
            abs_tol=1e-10
        ):
            raise RuntimeError(
                "Kernel B validation failed."
            )

    speed_a, eff_a = scaling_metrics(results_a)
    speed_b, eff_b = scaling_metrics(results_b)

    print("\n===== SCALING ANALYSIS =====")
    print(f"Kernel A Speedup: {speed_a:.3f}x")
    print(f"Kernel A Efficiency: {eff_a:.3f}")
    print(f"Kernel B Speedup: {speed_b:.3f}x")
    print(f"Kernel B Efficiency: {eff_b:.3f}")

    if eff_a < eff_b:
        print(
            "\nOBSERVATION: Kernel A shows "
            "worse scaling efficiency."
        )
        print(
            "Memory bandwidth saturation is "
            "a possible bottleneck."
        )
    elif eff_b < eff_a:
        print(
            "\nOBSERVATION: Kernel B shows "
            "worse scaling efficiency."
        )
        print(
            "Memory saturation of Kernel A "
            "is not demonstrated by this comparison."
        )
    else:
        print(
            "\nOBSERVATION: Both kernels show "
            "similar scaling efficiency."
        )

    # Detect whether memory kernel scaling has stalled
    time_2 = next(
        t for c, t in results_a if c == 2
    )
    time_max = results_a[-1][1]

    if max_threads > 2:
        improvement = time_2 / time_max

        print(
            f"\nKernel A speedup from 2 to "
            f"{max_threads} threads: "
            f"{improvement:.3f}x"
        )

        if improvement <= 1.10:
            print(
                "Kernel A scaling STALLED: "
                "consistent with possible "
                "memory bandwidth saturation."
            )
        else:
            print(
                "Kernel A scaling did not clearly "
                "stall between 2 and maximum threads."
            )
    else:
        print(
            "Only two thread levels available; "
            "cannot test scaling beyond 2."
        )

    print("\nValidation: PASSED")


if __name__ == "__main__":
    main()
