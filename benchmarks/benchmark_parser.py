from time import perf_counter
from pathlib import Path
from isse.io import parse_gpumd_dump


def benchmark(func):
    start = perf_counter()
    result = func()
    elapsed = (perf_counter() - start) * 1000
    return result, elapsed


filename = Path(__file__).resolve().parent / "traj2ps.xyz"

# Warm-up
trajectory = parse_gpumd_dump(filename)
frame = trajectory[0]

# Indexing
trajectory, elapsed_index = benchmark(lambda: parse_gpumd_dump(filename))

# Single frame
frame, elapsed_read = benchmark(lambda: trajectory[0])


# Full trajectory
def read_all_frames():
    for i in range(len(trajectory)):
        frame = trajectory[i]
    return frame


frame, elapsed_all = benchmark(read_all_frames)

print(f"Benchmark for {len(trajectory)} frames")
print(f"Elapsed time for indexing = {elapsed_index:.6f} ms")
print(f"Elapsed time for reading 1 frame = {elapsed_read:.6f} ms")
print(f"Elapsed time for reading all frames = {elapsed_all:.6f} ms")
