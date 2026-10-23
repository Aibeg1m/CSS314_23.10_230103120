
import time
import threading
import platform

STUDENT_ID = 230103120
THREADS = 4
INCREMENTS = 2_000_000
EXPECTED = THREADS * INCREMENTS
YIELD_EVERY = 10_000


def run_test(use_lock):
    shared_counter = [0]
    lock = threading.Lock()
    start_barrier = threading.Barrier(THREADS + 1)
    workers = []

    def worker():
        start_barrier.wait()

        for i in range(INCREMENTS):
            if use_lock:
                # Safe read-modify-write
                with lock:
                    value = shared_counter[0]

                    if i % YIELD_EVERY == 0:
                        time.sleep(0)

                    shared_counter[0] = value + 1
            else:
                # Unsafe read-modify-write
                value = shared_counter[0]

                if i % YIELD_EVERY == 0:
                    time.sleep(0)

                shared_counter[0] = value + 1

    for _ in range(THREADS):
        thread = threading.Thread(target=worker)
        workers.append(thread)
        thread.start()

    start_time = time.perf_counter()
    start_barrier.wait()

    for thread in workers:
        thread.join()

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000

    return shared_counter[0], elapsed_ms


def main():
    print("===== TASK 6: RACE CONDITION =====")
    print(f"Student ID: {STUDENT_ID}")
    print(f"OS: {platform.platform()}")
    print(f"Threads: {THREADS}")
    print(f"Increments per Thread: {INCREMENTS:,}")
    print(f"Expected Final Value: {EXPECTED:,}")

    print("\n===== WITHOUT LOCK =====")

    actual_unsafe, time_unsafe = run_test(
        use_lock=False
    )

    lost_updates = EXPECTED - actual_unsafe
    lost_percentage = (
        lost_updates / EXPECTED
    ) * 100

    print(f"Expected: {EXPECTED:,}")
    print(f"Actual: {actual_unsafe:,}")
    print(f"Lost Updates: {lost_updates:,}")
    print(f"Lost Percentage: {lost_percentage:.4f}%")
    print(f"Wall Time: {time_unsafe:.3f} ms")

    print("\n===== WITH LOCK =====")

    actual_safe, time_safe = run_test(
        use_lock=True
    )

    print(f"Expected: {EXPECTED:,}")
    print(f"Actual: {actual_safe:,}")
    print(f"Lost Updates: {EXPECTED - actual_safe:,}")
    print(f"Wall Time: {time_safe:.3f} ms")

    if actual_safe != EXPECTED:
        raise RuntimeError("Lock validation failed!")

    print("\n===== SYNCHRONIZATION COST =====")

    penalty_ms = time_safe - time_unsafe

    if time_unsafe > 0:
        penalty_pct = (
            penalty_ms / time_unsafe
        ) * 100
        ratio = time_safe / time_unsafe
    else:
        penalty_pct = 0
        ratio = 0

    print(f"Without Lock: {time_unsafe:.3f} ms")
    print(f"With Lock: {time_safe:.3f} ms")
    print(f"Time Difference: {penalty_ms:+.3f} ms")
    print(f"Time Difference (%): {penalty_pct:+.2f}%")
    print(f"Execution Ratio: {ratio:.3f}x")

    print("\nValidation: PASSED")
    print("Safe counter matches expected value.")


if __name__ == "__main__":
    main()
