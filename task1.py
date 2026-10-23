
import os
import platform
import time
import math
import numpy as np

# Student information
STUDENT_ID = 230103120
N = 20_000_000

# Hardware probe
print("===== TASK 1: HARDWARE PROBE =====")
print(f"Student ID: {STUDENT_ID}")
print(f"OS: {platform.platform()}")
print(f"CPU Model: {platform.processor()}")
print(f"Logical Cores: {os.cpu_count()}")

# Generate 20 million float64 elements
print("\n===== ARRAY GENERATION =====")
rng = np.random.default_rng(seed=STUDENT_ID)
data = rng.random(N, dtype=np.float64)

print(f"Array Size: {len(data)}")
print(f"Data Type: {data.dtype}")

# Serial computation (single thread)
print("\n===== SERIAL BASELINE =====")

start = time.perf_counter()

# Pass 1: calculate sum
total = 0.0
for value in data:
    total += float(value)

mean = total / N

# Pass 2: calculate standard deviation
squared_diff_sum = 0.0
for value in data:
    diff = float(value) - mean
    squared_diff_sum += diff * diff

std_dev = math.sqrt(squared_diff_sum / N)

end = time.perf_counter()
elapsed_ms = (end - start) * 1000

print(f"Sum: {total:.6f}")
print(f"Standard Deviation: {std_dev:.6f}")
print(f"Execution Time: {elapsed_ms:.3f} ms")
print("Execution Mode: Serial (single thread)")
