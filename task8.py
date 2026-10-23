
import os
import time
import platform
import statistics

import numpy as np
import numba
from numba import njit, prange

STUDENT_ID = 230103120
N = 1024
ROUNDS = 3


# Ordinary matrix multiplication, parallel by rows
@njit(parallel=True)
def matmul_normal(a, b):
    n = a.shape[0]
    c = np.zeros((n, n), dtype=np.float64)

    for i in prange(n):
        for k in range(n):
            value = a[i, k]
            for j in range(n):
                c[i, j] += value * b[k, j]

    return c


# Blocked multiplication, parallel by row tiles
@njit(parallel=True)
def matmul_tiled(a, b, tile):
    n = a.shape[0]
    c = np.zeros((n, n), dtype=np.float64)

    num_tiles = (n + tile - 1) // tile

    for block_i in prange(num_tiles):
        ii = block_i * tile
        i_end = min(ii + tile, n)

        for jj in range(0, n, tile):
            j_end = min(jj + tile, n)

            for kk in range(0, n, tile):
                k_end = min(kk + tile, n)

                for i in range(ii, i_end):
                    for k in range(kk, k_end):
                        value = a[i, k]

                        for j in range(jj, j_end):
                            c[i, j] += value * b[k, j]

    return c


def benchmark(func, a, b, tile=None):
    times = []
    result = None

    for _ in range(ROUNDS):
        start = time.perf_counter()

        if tile is None:
            result = func(a, b)
        else:
            result = func(a, b, tile)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        times.append(elapsed)

    return statistics.median(times), result


def main():
    logical_cores = os.cpu_count() or 1

    threads = min(
        logical_cores,
        numba.config.NUMBA_NUM_THREADS
    )

    numba.set_num_threads(threads)

    print("===== TASK 8: COMPUTE GEOMETRY =====")
    print(f"Student ID: {STUDENT_ID}")
    print(f"OS: {platform.platform()}")
    print(f"CPU: {platform.processor()}")
    print(f"Logical Cores: {logical_cores}")
    print(f"Active Threads: {numba.get_num_threads()}")
    print(f"Matrix Size: {N} x {N}")
    print("Data Type: float64")
    print(f"Benchmark Rounds: {ROUNDS}")

    rng = np.random.default_rng(STUDENT_ID)

    a = rng.random((N, N), dtype=np.float64)
    b = rng.random((N, N), dtype=np.float64)

    # Compile both kernels before timing
    small_a = a[:16, :16].copy()
    small_b = b[:16, :16].copy()

    matmul_normal(small_a, small_b)
    matmul_tiled(small_a, small_b, 16)
    matmul_tiled(small_a, small_b, 64)

    print("\nRunning Non-Tiled...")
    normal_ms, normal_result = benchmark(
        matmul_normal, a, b
    )

    print("Running Tiled 16x16...")
    tile16_ms, tile16_result = benchmark(
        matmul_tiled, a, b, 16
    )

    print("Running Tiled 64x64...")
    tile64_ms, tile64_result = benchmark(
        matmul_tiled, a, b, 64
    )

    # Check numerical correctness
    valid16 = np.allclose(
        normal_result, tile16_result,
        rtol=1e-10, atol=1e-10
    )
    valid64 = np.allclose(
        normal_result, tile64_result,
        rtol=1e-10, atol=1e-10
    )

    if not valid16 or not valid64:
        raise RuntimeError(
            "Matrix multiplication validation failed!"
        )

    print("\n===== BENCHMARK RESULTS =====")
    print(
        f"{'Strategy':<20}"
        f"{'Wall Time (ms)':<20}"
        f"{'Speedup':<15}"
    )
    print("-" * 55)

    results = [
        ("Non-Tiled", normal_ms),
        ("Tiled 16x16", tile16_ms),
        ("Tiled 64x64", tile64_ms)
    ]

    for name, elapsed in results:
        speedup = normal_ms / elapsed

        print(
            f"{name:<20}"
            f"{elapsed:<20.3f}"
            f"{speedup:<15.3f}"
        )

    fastest = min(results, key=lambda item: item[1])

    print("\n===== ANALYSIS =====")
    print(f"Fastest Strategy: {fastest[0]}")

    print(
        "16x16 vs Non-Tiled: "
        f"{normal_ms / tile16_ms:.3f}x"
    )
    print(
        "64x64 vs Non-Tiled: "
        f"{normal_ms / tile64_ms:.3f}x"
    )

    print(
        "\nNote: Runtime differences are measured."
    )
    print(
        "CPU cache miss latency is not directly measured."
    )
    print(
        "Tiling may improve cache locality, but actual "
        "cache misses require hardware profiling."
    )

    print("\nValidation: PASSED")


if __name__ == "__main__":
    main()
