
import os
import time
import platform
import statistics

import numpy as np
import numba
from numba import njit, prange

STUDENT_ID = 230103120

SIZES = [
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000
]

A = 2.5
B = 1.5
ROUNDS = 7


@njit
def serial_operation(x, y, a, b):
    for i in range(len(x)):
        y[i] = a * x[i] + b


@njit(parallel=True)
def parallel_operation(x, y, a, b):
    for i in prange(len(x)):
        y[i] = a * x[i] + b


def measure(func, x, y, repetitions):
    start = time.perf_counter()

    for _ in range(repetitions):
        func(x, y, A, B)

    elapsed = time.perf_counter() - start

    # Average time per operation in milliseconds
    return elapsed * 1000 / repetitions


def choose_repetitions(x, y):
    # Calibrate based on the slower mode
    t_serial = measure(serial_operation, x, y, 1)
    t_parallel = measure(parallel_operation, x, y, 1)

    slowest = max(t_serial, t_parallel, 0.001)

    # Aim for at least 40 ms per measurement batch
    repetitions = int(40.0 / slowest)

    return max(1, min(repetitions, 1000))


def benchmark_size(n):
    rng = np.random.default_rng(STUDENT_ID)
    x = rng.random(n, dtype=np.float64)

    y_serial = np.empty_like(x)
    y_parallel = np.empty_like(x)

    repetitions = choose_repetitions(x, y_serial)

    serial_times = []
    parallel_times = []

    for round_id in range(ROUNDS):
        # Alternate order to reduce measurement bias
        if round_id % 2 == 0:
            t_s = measure(
                serial_operation,
                x, y_serial, repetitions
            )
            t_p = measure(
                parallel_operation,
                x, y_parallel, repetitions
            )
        else:
            t_p = measure(
                parallel_operation,
                x, y_parallel, repetitions
            )
            t_s = measure(
                serial_operation,
                x, y_serial, repetitions
            )

        serial_times.append(t_s)
        parallel_times.append(t_p)

    # Validate both implementations
    if not np.allclose(
        y_serial, y_parallel,
        rtol=1e-12, atol=1e-12
    ):
        raise RuntimeError(
            f"Results do not match for N={n}"
        )

    serial_ms = statistics.median(serial_times)
    parallel_ms = statistics.median(parallel_times)

    speedup = serial_ms / parallel_ms

    return {
        "n": n,
        "serial": serial_ms,
        "parallel": parallel_ms,
        "speedup": speedup,
        "repetitions": repetitions
    }


def detect_crossover(results):
    print("\n===== CROSSOVER DETECTION =====")

    found = False

    for i in range(1, len(results)):
        previous = results[i - 1]
        current = results[i]

        prev_speedup = previous["speedup"]
        curr_speedup = current["speedup"]

        if prev_speedup <= 1.0 and curr_speedup > 1.0:
            found = True

            print("SLOWER -> FASTER transition found!")
            print(
                f"Parallel slower at N = "
                f"{previous['n']:,}"
            )
            print(
                f"Parallel faster at N = "
                f"{current['n']:,}"
            )
            print(
                "Crossover range: "
                f"{previous['n']:,} < N <= "
                f"{current['n']:,}"
            )

    if not found:
        print(
            "No slower-to-faster transition detected "
            "in the tested sizes."
        )

        faster = [
            r["n"] for r in results
            if r["speedup"] > 1.0
        ]

        if faster:
            print(
                f"Parallel faster at these tested sizes: "
                f"{faster}"
            )
        else:
            print(
                "Serial faster or equal at all tested sizes."
            )

    print(
        "\nNote: The range is bounded by tested "
        "array sizes, not an exact integer threshold."
    )


def main():
    available_cores = os.cpu_count() or 1

    # Use the maximum supported Numba thread count,
    # up to the available logical cores.
    thread_count = min(
        available_cores,
        numba.config.NUMBA_NUM_THREADS
    )

    numba.set_num_threads(thread_count)

    print("===== TASK 5: OVERHEAD CROSSOVER =====")
    print(f"Student ID: {STUDENT_ID}")
    print(f"OS: {platform.platform()}")
    print(f"CPU: {platform.processor()}")
    print(f"Logical Cores: {available_cores}")
    print(f"Parallel Threads: {numba.get_num_threads()}")
    print(f"Numba Version: {numba.__version__}")
    print(f"Operation: y[i] = {A} * x[i] + {B}")
    print(f"Benchmark Rounds: {ROUNDS}")

    # JIT compilation happens outside timed benchmarks
    warm_x = np.ones(100, dtype=np.float64)
    warm_y = np.empty_like(warm_x)

    serial_operation(warm_x, warm_y, A, B)
    parallel_operation(warm_x, warm_y, A, B)

    results = []

    print("\n===== BENCHMARK RESULTS =====")
    print(
        f"{'N':<12}"
        f"{'Serial (ms)':<17}"
        f"{'Parallel (ms)':<17}"
        f"{'Speedup':<12}"
        f"{'Winner':<12}"
    )
    print("-" * 70)

    for n in SIZES:
        result = benchmark_size(n)
        results.append(result)

        winner = (
            "Parallel"
            if result["speedup"] > 1.0
            else "Serial"
        )

        print(
            f"{n:<12}"
            f"{result['serial']:<17.6f}"
            f"{result['parallel']:<17.6f}"
            f"{result['speedup']:<12.3f}"
            f"{winner:<12}"
        )

    detect_crossover(results)

    print("\nValidation: PASSED")


if __name__ == "__main__":
    main()
