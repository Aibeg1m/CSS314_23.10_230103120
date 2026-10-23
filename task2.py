
import os
import time
import platform
import numpy as np
from multiprocessing import shared_memory
from concurrent.futures import ProcessPoolExecutor

STUDENT_ID = 230103120
ARRAY_SIZE = 20_000_000
PARALLEL_FRACTION = 0.95


def worker_sum(shm_name, array_size, start, end):
    shm = shared_memory.SharedMemory(name=shm_name)

    try:
        array = np.ndarray(
            (array_size,),
            dtype=np.float64,
            buffer=shm.buf
        )
        result = float(np.sum(array[start:end]))
        del array
        return result
    finally:
        shm.close()


def benchmark(shm_name, workers):
    chunk_size = (ARRAY_SIZE + workers - 1) // workers

    chunks = [
        (shm_name, ARRAY_SIZE, start,
         min(start + chunk_size, ARRAY_SIZE))
        for start in range(0, ARRAY_SIZE, chunk_size)
    ]

    start_time = time.perf_counter()

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(worker_sum, *chunk)
            for chunk in chunks
        ]
        partial_sums = [f.result() for f in futures]

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    return sum(partial_sums), elapsed_ms


def amdahl(workers):
    p = PARALLEL_FRACTION
    return 1 / ((1 - p) + p / workers)


def main():
    cores = os.cpu_count() or 1
    worker_counts = list(dict.fromkeys(
        [1, 2, 4, cores, cores * 2]
    ))

    print("===== TASK 2: MULTI-CORE SCALING =====")
    print(f"Student ID: {STUDENT_ID}")
    print(f"OS: {platform.system()} {platform.release()}")
    print(f"CPU: {platform.processor()}")
    print(f"Logical Cores: {cores}")
    print(f"Array Size: {ARRAY_SIZE}")
    print(f"Parallel Fraction: {PARALLEL_FRACTION}")

    rng = np.random.default_rng(seed=STUDENT_ID)
    data = rng.random(ARRAY_SIZE, dtype=np.float64)

    shm = shared_memory.SharedMemory(
        create=True,
        size=data.nbytes
    )

    try:
        shared_array = np.ndarray(
            data.shape,
            dtype=data.dtype,
            buffer=shm.buf
        )
        shared_array[:] = data

        del shared_array
        del data

        results = []

        for workers in worker_counts:
            total, elapsed = benchmark(shm.name, workers)
            results.append((workers, elapsed, total))

        baseline = results[0][1]
        reference_sum = results[0][2]

        print("\n===== BENCHMARK RESULTS =====")
        print(
            f"{'Cores':<10}"
            f"{'Wall Time (ms)':<20}"
            f"{'Speedup':<15}"
            f"{'Amdahl Upper Bound':<20}"
        )
        print("-" * 65)

        for workers, elapsed, total in results:
            speedup = baseline / elapsed
            theoretical = amdahl(workers)

            print(
                f"{workers:<10}"
                f"{elapsed:<20.3f}"
                f"{speedup:<15.3f}"
                f"{theoretical:<20.3f}"
            )

            if not np.isclose(
                total, reference_sum, rtol=1e-12
            ):
                raise ValueError(
                    f"Invalid sum with {workers} workers"
                )

        print("\nAll sums validated successfully.")

    finally:
        shm.close()
        shm.unlink()


if __name__ == "__main__":
    main()
