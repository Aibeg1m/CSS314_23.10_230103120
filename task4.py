
import time
import queue
import threading
import statistics
import platform

STUDENT_ID = 230103120
TOTAL_ITEMS = 1000
WORKERS = 4
CHUNK_SIZE = 5


def do_work(i):
    time.sleep(0.0001 * (i % 20))


def static_worker(worker_id, start, end,
                  start_barrier, finish_times,
                  item_counts):
    start_barrier.wait()

    for i in range(start, end):
        do_work(i)

    item_counts[worker_id] = end - start
    finish_times[worker_id] = time.perf_counter()


def dynamic_worker(worker_id, task_queue,
                   start_barrier, finish_times,
                   item_counts):
    start_barrier.wait()
    count = 0

    while True:
        try:
            chunk = task_queue.get_nowait()
        except queue.Empty:
            break

        for i in chunk:
            do_work(i)
            count += 1

    item_counts[worker_id] = count
    finish_times[worker_id] = time.perf_counter()


def run_static():
    threads = []
    finish_times = [0.0] * WORKERS
    item_counts = [0] * WORKERS

    barrier = threading.Barrier(WORKERS + 1)
    block_size = TOTAL_ITEMS // WORKERS

    for w in range(WORKERS):
        start = w * block_size
        end = (
            TOTAL_ITEMS if w == WORKERS - 1
            else (w + 1) * block_size
        )

        thread = threading.Thread(
            target=static_worker,
            args=(
                w, start, end, barrier,
                finish_times, item_counts
            )
        )
        threads.append(thread)
        thread.start()

    start_time = time.perf_counter()
    barrier.wait()

    for thread in threads:
        thread.join()

    total_time = time.perf_counter() - start_time

    return total_time, finish_times, item_counts


def run_dynamic():
    task_queue = queue.Queue()

    for start in range(0, TOTAL_ITEMS, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, TOTAL_ITEMS)
        task_queue.put(range(start, end))

    threads = []
    finish_times = [0.0] * WORKERS
    item_counts = [0] * WORKERS

    barrier = threading.Barrier(WORKERS + 1)

    for w in range(WORKERS):
        thread = threading.Thread(
            target=dynamic_worker,
            args=(
                w, task_queue, barrier,
                finish_times, item_counts
            )
        )
        threads.append(thread)
        thread.start()

    start_time = time.perf_counter()
    barrier.wait()

    for thread in threads:
        thread.join()

    total_time = time.perf_counter() - start_time

    return total_time, finish_times, item_counts


def show_result(name, result):
    total_time, finish_times, item_counts = result

    earliest = min(finish_times)
    latest = max(finish_times)
    completion_delta = latest - earliest

    print(f"\n===== {name} =====")
    print(f"Total Wall Time: {total_time * 1000:.3f} ms")

    for w in range(WORKERS):
        print(
            f"Worker {w + 1}: "
            f"{item_counts[w]} items"
        )

    print(
        f"Min Completion Time: "
        f"{(earliest - min(finish_times)) * 1000:.3f} ms"
    )
    print(
        f"Max Completion Time: "
        f"{completion_delta * 1000:.3f} ms"
    )
    print(
        f"Completion Delta: "
        f"{completion_delta * 1000:.3f} ms"
    )

    return total_time, completion_delta


def main():
    print("===== TASK 4: SCHEDULING UNDER SKEW =====")
    print(f"Student ID: {STUDENT_ID}")
    print(f"OS: {platform.platform()}")
    print(f"Total Items: {TOTAL_ITEMS}")
    print(f"Workers: {WORKERS}")
    print(f"Dynamic Chunk Size: {CHUNK_SIZE}")

    static_result = run_static()
    dynamic_result = run_dynamic()

    static_time, static_delta = show_result(
        "STRATEGY A: STATIC", static_result
    )

    dynamic_time, dynamic_delta = show_result(
        "STRATEGY B: DYNAMIC", dynamic_result
    )

    ratio = static_time / dynamic_time

    print("\n===== COMPARISON =====")
    print(
        f"{'Strategy':<12}"
        f"{'Wall Time (ms)':<20}"
        f"{'Completion Delta (ms)':<23}"
    )
    print("-" * 55)

    print(
        f"{'Static':<12}"
        f"{static_time * 1000:<20.3f}"
        f"{static_delta * 1000:<23.3f}"
    )

    print(
        f"{'Dynamic':<12}"
        f"{dynamic_time * 1000:<20.3f}"
        f"{dynamic_delta * 1000:<23.3f}"
    )

    print(f"\nExecution Ratio: {ratio:.3f}x")

    if ratio > 1:
        print("Dynamic scheduling was faster.")
    else:
        print("Static scheduling was faster or equal.")

    assert sum(static_result[2]) == TOTAL_ITEMS
    assert sum(dynamic_result[2]) == TOTAL_ITEMS

    print("Validation: PASSED")


if __name__ == "__main__":
    main()

