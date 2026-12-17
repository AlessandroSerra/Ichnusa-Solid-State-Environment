from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import random
import resource
import statistics
import subprocess
import sys

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parent.parent

FILENAME = SCRIPT.with_name("traj2ps.xyz")
OUTPUT_DIR = SCRIPT.parent / "results"

RUST_PYTHON = ROOT / ".venv-extxyz-ng/bin/python"

N_REPEATS = 10
N_WARMUP = 3

THREAD_COUNTS = (1, 2, 4, 6, 8, 10)

FRAME_COUNTS = (25, 50, 100, 200, 400)
ATOM_COUNTS = (128, 512, 1024, 2048, 3072)

RANDOM_SEED = 42
RANDOM_ACCESSES = 100


# --------------------------------------------------
# Benchmark definitions
# --------------------------------------------------


@dataclass(frozen=True)
class Implementation:
    name: str
    backend: str
    python: Path
    category: str
    n_threads: int = 1


@dataclass
class BenchmarkResult:
    implementation: Implementation
    filename: Path
    file_size_mb: float
    n_frames: int
    n_atoms: int
    timings: list[float]
    peak_memory_mb: list[float]

    @property
    def median(self) -> float:
        return statistics.median(self.timings)

    @property
    def mean(self) -> float:
        return statistics.mean(self.timings)

    @property
    def stddev(self) -> float:
        if len(self.timings) < 2:
            return 0.0

        return statistics.stdev(self.timings)

    @property
    def memory(self) -> float:
        return statistics.median(self.peak_memory_mb)

    @property
    def throughput(self) -> float:
        return self.file_size_mb / self.median

    @property
    def frames_per_second(self) -> float:
        return self.n_frames / self.median

    @property
    def atoms_per_second(self) -> float:
        return self.n_atoms / self.median


def get_implementations() -> list[Implementation]:

    python = Path(sys.executable)

    implementations = [
        Implementation(
            "ISSE Python",
            "isse-python",
            python,
            "Atoms",
        ),
        Implementation(
            "ISSE C++ lazy",
            "isse-cpp-lazy",
            python,
            "Atoms",
        ),
    ]

    for n_threads in THREAD_COUNTS:
        implementations.append(
            Implementation(
                f"ISSE C++ batch ({n_threads}T)",
                "isse-cpp-batch",
                python,
                "Atoms",
                n_threads,
            )
        )

    implementations.extend(
        [
            Implementation(
                "ASE extxyz",
                "ase",
                python,
                "Atoms",
            ),
            Implementation(
                "ASE cextxyz",
                "cextxyz",
                python,
                "Atoms",
            ),
            Implementation(
                "extxyz native",
                "extxyz",
                python,
                "Native",
            ),
            Implementation(
                "extxyz native dispatch",
                "extxyz-dispatch",
                python,
                "Native",
            ),
        ]
    )

    if RUST_PYTHON.is_file():
        implementations.append(
            Implementation(
                "extxyz-ng (Rust)",
                "extxyz-ng",
                RUST_PYTHON,
                "Native",
            )
        )

    return implementations


# --------------------------------------------------
# Reader initialization
# --------------------------------------------------


def get_reader(
    backend: str,
    filename: Path,
    n_threads: int,
):
    """
    Initialize the requested reader outside the timed region.

    Import time is excluded from all measurements.
    """

    if backend.startswith("isse"):
        from isse.io import parse_gpumd_dump

        if backend == "isse-python":

            def reader():
                trajectory = parse_gpumd_dump(
                    filename,
                    backend="python",
                )

                return trajectory.read_frames()

        elif backend == "isse-cpp-lazy":

            def reader():
                trajectory = parse_gpumd_dump(
                    filename,
                    backend="cpp",
                )

                return list(trajectory)

        else:

            def reader():
                trajectory = parse_gpumd_dump(
                    filename,
                    backend="cpp",
                )

                return trajectory.read_frames(
                    n_threads=n_threads,
                )

        return reader

    if backend in ("ase", "cextxyz"):
        from ase.io import read

        file_format = "extxyz" if backend == "ase" else "cextxyz"

        def reader():
            return read(
                str(filename),
                index=":",
                format=file_format,
            )

        return reader

    if backend in ("extxyz", "extxyz-dispatch"):
        import extxyz

        def reader():
            kwargs = {
                "index": ":",
                "use_cextxyz": True,
                "use_regex": False,
            }

            if backend == "extxyz-dispatch":
                kwargs["use_cleri"] = False

            frames = extxyz.read_dicts(
                str(filename),
                **kwargs,
            )

            if isinstance(frames, list):
                return frames

            return [frames]

        return reader

    if backend == "extxyz-ng":
        from extxyz import read_frames_from_file

        def reader():
            return list(read_frames_from_file(filename))

        return reader

    raise ValueError(f"Unknown backend: {backend}")


# --------------------------------------------------
# Isolated worker
# --------------------------------------------------


def peak_rss_mb() -> float:
    """
    Return process peak resident memory in decimal MB.

    macOS reports ru_maxrss in bytes.
    Linux reports ru_maxrss in KiB.
    """

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    if sys.platform == "darwin":
        return rss / 1e6

    return rss * 1024 / 1e6


def worker(
    backend: str,
    filename: Path,
    n_threads: int,
) -> None:

    reader = get_reader(
        backend,
        filename,
        n_threads,
    )

    gc.collect()

    start = perf_counter()

    frames = reader()

    elapsed = perf_counter() - start

    # Measure RSS while all frames remain alive.
    memory = peak_rss_mb()

    result = {
        "elapsed": elapsed,
        "peak_rss_mb": memory,
        "n_frames": len(frames),
    }

    print(json.dumps(result))


def run_worker(
    implementation: Implementation,
    filename: Path,
) -> dict:

    command = [
        str(implementation.python),
        str(SCRIPT),
        str(filename),
        "--worker",
        implementation.backend,
        "--threads",
        str(implementation.n_threads),
    ]

    process = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    if process.returncode != 0:
        raise RuntimeError(f"{implementation.name} failed:\n{process.stderr}")

    return json.loads(process.stdout.strip().splitlines()[-1])


# --------------------------------------------------
# Dataset utilities
# --------------------------------------------------


def dataset_info(filename: Path) -> tuple[int, int]:

    n_frames = 0
    n_atoms = 0

    with filename.open("rb") as file:
        while True:
            line = file.readline()

            if not line:
                break

            natoms = int(line)

            if not file.readline():
                raise ValueError("Missing frame header")

            for _ in range(natoms):
                if not file.readline():
                    raise ValueError("Incomplete frame")

            n_frames += 1
            n_atoms += natoms

    return n_frames, n_atoms


def warm_file_cache(filename: Path) -> None:

    with filename.open("rb") as file:
        while file.read(8 * 1024 * 1024):
            pass


def create_dataset(
    source: Path,
    destination: Path,
    max_frames: int | None = None,
    max_atoms: int | None = None,
) -> None:
    """
    Generate a benchmark subset preserving the original
    header and per-atom property layout.

    Atom subsets are intended for I/O benchmarks only.
    """

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (
        source.open("rb") as src,
        destination.open("wb") as dst,
    ):
        frame_index = 0

        while True:
            if max_frames is not None and frame_index >= max_frames:
                break

            line = src.readline()

            if not line:
                break

            natoms = int(line)
            header = src.readline()

            if not header:
                raise ValueError("Missing frame header")

            selected_atoms = natoms if max_atoms is None else min(natoms, max_atoms)

            dst.write(f"{selected_atoms}\n".encode())
            dst.write(header)

            for atom_index in range(natoms):
                atom_line = src.readline()

                if not atom_line:
                    raise ValueError("Incomplete frame")

                if atom_index < selected_atoms:
                    dst.write(atom_line)

            frame_index += 1


# --------------------------------------------------
# Numerical validation
# --------------------------------------------------


def compare_isse_frames(expected, actual) -> None:

    import numpy as np

    assert len(expected) == len(actual)
    assert expected.symbols == actual.symbols
    assert expected.info == actual.info

    for attribute in (
        "cell",
        "positions",
        "velocities",
        "forces",
        "unwrapped_positions",
        "masses",
    ):
        left = getattr(expected, attribute)
        right = getattr(actual, attribute)

        if left is None:
            assert right is None
        else:
            assert right is not None

            np.testing.assert_array_equal(
                left,
                right,
            )

    assert expected.arrays.keys() == actual.arrays.keys()

    for key in expected.arrays:
        np.testing.assert_array_equal(
            expected.arrays[key],
            actual.arrays[key],
        )


def compare_ase_frames(expected, actual) -> set[str]:

    import numpy as np

    assert len(expected) == len(actual)

    assert expected.symbols == actual.get_chemical_symbols()

    np.testing.assert_allclose(
        expected.positions,
        actual.get_positions(),
        rtol=0.0,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        expected.cell,
        actual.cell.array,
        rtol=0.0,
        atol=1e-12,
    )

    checked = {
        "symbols",
        "positions",
        "cell",
    }

    # Compare raw GPUMD velocities rather than ASE's
    # derived velocities, whose unit conventions may differ.

    if expected.velocities is not None:
        if "vel" in actual.arrays:
            np.testing.assert_allclose(
                expected.velocities,
                actual.arrays["vel"],
                rtol=0.0,
                atol=1e-12,
            )

            checked.add("velocities")

    if expected.unwrapped_positions is not None:
        if "unwrapped_position" in actual.arrays:
            np.testing.assert_allclose(
                expected.unwrapped_positions,
                actual.arrays["unwrapped_position"],
                rtol=0.0,
                atol=1e-12,
            )

            checked.add("unwrapped_positions")

    if expected.masses is not None:
        if "mass" in actual.arrays:
            masses = actual.arrays["mass"]
        elif "masses" in actual.arrays:
            masses = actual.arrays["masses"]
        else:
            masses = None

        if masses is not None:
            np.testing.assert_allclose(
                expected.masses,
                masses,
                rtol=0.0,
                atol=1e-12,
            )

            checked.add("masses")

    if expected.forces is not None:
        forces = actual.arrays.get("force")

        if forces is None:
            forces = actual.arrays.get("forces")

        if forces is None and actual.calc is not None:
            forces = actual.calc.results.get("forces")

        if forces is not None:
            np.testing.assert_allclose(
                expected.forces,
                forces,
                rtol=0.0,
                atol=1e-12,
            )

            checked.add("forces")

    if "groups" in expected.arrays:
        groups = actual.arrays.get("group")

        if groups is None:
            groups = actual.arrays.get("groups")

        if groups is not None:
            np.testing.assert_array_equal(
                expected.arrays["groups"],
                groups,
            )

            checked.add("groups")

    if "timestep" in expected.info and "Time" in actual.info:
        np.testing.assert_allclose(
            float(expected.info["timestep"]),
            float(actual.info["Time"]),
            rtol=0.0,
            atol=1e-12,
        )

        checked.add("timestep")

    return checked


def compare_native_frames(expected, actual) -> set[str]:

    import numpy as np

    assert len(expected) == actual.natoms

    np.testing.assert_allclose(
        expected.cell,
        actual.cell,
        rtol=0.0,
        atol=1e-12,
    )

    checked = {"cell", "natoms"}

    arrays = actual.arrays

    mappings = {
        "positions": ("pos", "positions"),
        "velocities": ("vel", "velocities"),
        "forces": ("force", "forces"),
        "masses": ("mass", "masses"),
        "unwrapped_positions": (
            "unwrapped_position",
            "unwrapped_positions",
        ),
    }

    for attribute, keys in mappings.items():
        reference = getattr(expected, attribute)

        if reference is None:
            continue

        for key in keys:
            if key not in arrays:
                continue

            np.testing.assert_allclose(
                reference,
                arrays[key],
                rtol=0.0,
                atol=1e-12,
            )

            checked.add(attribute)
            break

    if "species" in arrays:
        np.testing.assert_array_equal(
            expected.symbols,
            arrays["species"],
        )

        checked.add("symbols")

    if "groups" in expected.arrays and "group" in arrays:
        np.testing.assert_array_equal(
            expected.arrays["groups"],
            arrays["group"],
        )

        checked.add("groups")

    if "timestep" in expected.info and "Time" in actual.info:
        np.testing.assert_allclose(
            float(expected.info["timestep"]),
            float(actual.info["Time"]),
            rtol=0.0,
            atol=1e-12,
        )

        checked.add("timestep")

    assert "positions" in checked

    return checked


def validate(
    filename: Path,
    implementations: list[Implementation],
) -> list[Implementation]:

    from isse.io import parse_gpumd_dump

    print("\nNumerical validation")

    reference = parse_gpumd_dump(
        filename,
        backend="python",
    ).read_frames()

    available = []

    for implementation in implementations:
        try:
            if implementation.backend == "extxyz-ng":
                result = run_worker(
                    implementation,
                    filename,
                )

                assert result["n_frames"] == len(reference)

                print(f"  {implementation.name}: FRAME COUNT ONLY")

                available.append(implementation)
                continue

            reader = get_reader(
                implementation.backend,
                filename,
                implementation.n_threads,
            )

            frames = reader()

            assert len(frames) == len(reference)

            checked = None

            for expected, actual in zip(
                reference,
                frames,
                strict=True,
            ):
                if implementation.backend.startswith("isse"):
                    compare_isse_frames(
                        expected,
                        actual,
                    )

                elif implementation.backend in (
                    "ase",
                    "cextxyz",
                ):
                    fields = compare_ase_frames(
                        expected,
                        actual,
                    )

                    checked = fields if checked is None else checked & fields

                else:
                    fields = compare_native_frames(
                        expected,
                        actual,
                    )

                    checked = fields if checked is None else checked & fields

            if checked is None:
                details = "all ISSE fields"
            else:
                details = ", ".join(sorted(checked))

            print(f"  {implementation.name}: PASSED ({details})")

            available.append(implementation)

            del frames

        except Exception as error:
            if implementation.backend.startswith("isse"):
                raise

            print(f"  {implementation.name}: EXCLUDED ({error})")

    del reference

    return available


# --------------------------------------------------
# End-to-end benchmark
# --------------------------------------------------


def benchmark_dataset(
    filename: Path,
    implementations: list[Implementation],
    n_repeats: int,
    n_warmup: int,
) -> list[BenchmarkResult]:

    n_frames, n_atoms = dataset_info(filename)

    file_size_mb = filename.stat().st_size / 1e6

    print("\nDataset")
    print("-" * 60)
    print(f"File:          {filename.name}")
    print(f"Size:          {file_size_mb:.2f} MB")
    print(f"Frames:        {n_frames}")
    print(f"Atom rows:     {n_atoms:,}")
    print(f"Repetitions:   {n_repeats}")
    print(f"Warmups:       {n_warmup}")

    warm_file_cache(filename)

    results = {
        implementation.name: BenchmarkResult(
            implementation=implementation,
            filename=filename,
            file_size_mb=file_size_mb,
            n_frames=n_frames,
            n_atoms=n_atoms,
            timings=[],
            peak_memory_mb=[],
        )
        for implementation in implementations
    }

    rng = random.Random(RANDOM_SEED)

    for iteration in range(n_warmup + n_repeats):
        order = implementations.copy()

        rng.shuffle(order)

        is_warmup = iteration < n_warmup

        if is_warmup:
            label = f"Warmup {iteration + 1}/{n_warmup}"
        else:
            label = f"Repeat {iteration - n_warmup + 1}/{n_repeats}"

        print(f"\n{label}", flush=True)

        for implementation in order:
            result = run_worker(
                implementation,
                filename,
            )

            assert result["n_frames"] == n_frames

            elapsed = result["elapsed"]
            memory = result["peak_rss_mb"]

            print(
                f"  {implementation.name:<30}"
                f"{elapsed * 1000:>10.3f} ms"
                f"{memory:>10.2f} MB",
                flush=True,
            )

            if not is_warmup:
                benchmark_result = results[implementation.name]

                benchmark_result.timings.append(elapsed)

                benchmark_result.peak_memory_mb.append(memory)

    return list(results.values())


# --------------------------------------------------
# Reporting
# --------------------------------------------------


def print_results(
    results: list[BenchmarkResult],
) -> None:

    baseline = next(
        (result for result in results if result.implementation.name == "ASE extxyz"),
        None,
    )

    for category in ("Atoms", "Native"):
        selected = [
            result for result in results if result.implementation.category == category
        ]

        if not selected:
            continue

        selected.sort(key=lambda result: result.median)

        print(f"\n{category} readers")

        header = (
            f"{'Implementation':<30}"
            f"{'Median ms':>12}"
            f"{'Std ms':>10}"
            f"{'MB/s':>12}"
            f"{'Matoms/s':>12}"
            f"{'RSS MB':>12}"
            f"{'vs ASE':>10}"
        )

        print("=" * len(header))
        print(header)
        print("=" * len(header))

        for result in selected:
            speedup = (
                f"{baseline.median / result.median:.2f}x"
                if baseline is not None
                else "-"
            )

            print(
                f"{result.implementation.name:<30}"
                f"{result.median * 1000:>12.3f}"
                f"{result.stddev * 1000:>10.3f}"
                f"{result.throughput:>12.2f}"
                f"{result.atoms_per_second / 1e6:>12.3f}"
                f"{result.memory:>12.2f}"
                f"{speedup:>10}"
            )

        print("=" * len(header))

    print_parallel_scaling(results)


def print_parallel_scaling(
    results: list[BenchmarkResult],
) -> None:

    selected = [
        result
        for result in results
        if result.implementation.backend == "isse-cpp-batch"
    ]

    if not selected:
        return

    selected.sort(key=lambda result: result.implementation.n_threads)

    serial = selected[0]

    if serial.implementation.n_threads != 1:
        return

    print("\nISSE end-to-end parallel scaling")

    print(f"{'Threads':>8}{'Median ms':>14}{'Speedup':>12}{'Efficiency':>14}")

    for result in selected:
        n_threads = result.implementation.n_threads

        speedup = serial.median / result.median

        efficiency = speedup / n_threads * 100

        print(
            f"{n_threads:>8}"
            f"{result.median * 1000:>14.3f}"
            f"{speedup:>11.2f}x"
            f"{efficiency:>13.2f}%"
        )


def save_results(
    results: list[BenchmarkResult],
    destination: Path,
) -> None:

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with destination.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "dataset",
                "implementation",
                "category",
                "threads",
                "file_size_mb",
                "n_frames",
                "n_atom_rows",
                "median_ms",
                "mean_ms",
                "stddev_ms",
                "throughput_mb_s",
                "frames_s",
                "million_atom_rows_s",
                "peak_rss_mb",
                "timings_ms",
                "rss_samples_mb",
            ]
        )

        for result in results:
            writer.writerow(
                [
                    result.filename.name,
                    result.implementation.name,
                    result.implementation.category,
                    result.implementation.n_threads,
                    result.file_size_mb,
                    result.n_frames,
                    result.n_atoms,
                    result.median * 1000,
                    result.mean * 1000,
                    result.stddev * 1000,
                    result.throughput,
                    result.frames_per_second,
                    result.atoms_per_second / 1e6,
                    result.memory,
                    json.dumps([t * 1000 for t in result.timings]),
                    json.dumps(result.peak_memory_mb),
                ]
            )

    print(f"\nResults saved to {destination}")


# --------------------------------------------------
# Indexing and random access
# --------------------------------------------------


def measure(function, repeats: int) -> list[float]:

    timings = []

    for _ in range(repeats):
        gc.collect()

        start = perf_counter()

        result = function()

        timings.append(perf_counter() - start)

        del result

    return timings


def benchmark_indexing(
    filename: Path,
    n_repeats: int,
) -> None:

    from isse.io import parse_gpumd_dump

    print("\nIndexing benchmark")

    for backend in ("python", "cpp"):
        parse_gpumd_dump(
            filename,
            backend=backend,
        )

        timings = measure(
            lambda: parse_gpumd_dump(
                filename,
                backend=backend,
            ),
            n_repeats,
        )

        print(f"  ISSE {backend:<10}{statistics.median(timings) * 1000:>10.3f} ms")


def benchmark_random_access(
    filename: Path,
    n_repeats: int,
) -> None:

    from isse.io import parse_gpumd_dump

    print("\nRandom access benchmark")
    print("Indexing excluded; no frame caching.")

    rng = random.Random(RANDOM_SEED)

    reference = parse_gpumd_dump(
        filename,
        backend="python",
    )

    indices = [rng.randrange(len(reference)) for _ in range(RANDOM_ACCESSES)]

    for backend in ("python", "cpp"):
        trajectory = parse_gpumd_dump(
            filename,
            backend=backend,
        )

        def read_random_frames():

            for index in indices:
                atoms = trajectory[index]
                del atoms

        read_random_frames()

        timings = measure(
            read_random_frames,
            n_repeats,
        )

        elapsed = statistics.median(timings)

        latency_ms = elapsed / RANDOM_ACCESSES * 1000

        print(
            f"  ISSE {backend:<10}"
            f"{elapsed * 1000:>10.3f} ms total"
            f"{latency_ms:>10.4f} ms/frame"
            f"{RANDOM_ACCESSES / elapsed:>12.2f} frames/s"
        )


# --------------------------------------------------
# Dataset scaling
# --------------------------------------------------


def benchmark_scaling(
    filename: Path,
    implementations: list[Implementation],
    n_repeats: int,
    n_warmup: int,
) -> list[BenchmarkResult]:

    dataset_dir = OUTPUT_DIR / "datasets"

    results = []

    # Use representative thread counts to limit runtime.

    selected = [
        implementation
        for implementation in implementations
        if (
            implementation.backend != "isse-cpp-batch"
            or implementation.n_threads in (1, 6, 10)
        )
    ]

    print("\nScaling with number of frames")

    for n_frames in FRAME_COUNTS:
        destination = dataset_dir / f"frames_{n_frames}.xyz"

        create_dataset(
            filename,
            destination,
            max_frames=n_frames,
        )

        current = benchmark_dataset(
            destination,
            selected,
            n_repeats,
            n_warmup,
        )

        print_results(current)

        results.extend(current)

    print("\nScaling with atoms per frame")

    for n_atoms in ATOM_COUNTS:
        destination = dataset_dir / f"atoms_{n_atoms}.xyz"

        create_dataset(
            filename,
            destination,
            max_atoms=n_atoms,
        )

        current = benchmark_dataset(
            destination,
            selected,
            n_repeats,
            n_warmup,
        )

        print_results(current)

        results.extend(current)

    return results


# --------------------------------------------------
# Environment metadata
# --------------------------------------------------


def print_environment() -> None:

    print("\nEnvironment")
    print("-" * 60)

    print(f"Platform:     {platform.platform()}")
    print(f"Architecture: {platform.machine()}")
    print(f"Python:       {platform.python_version()}")

    if sys.platform == "darwin":
        for key in (
            "machdep.cpu.brand_string",
            "hw.physicalcpu",
            "hw.logicalcpu",
            "hw.memsize",
        ):
            result = subprocess.run(
                ["sysctl", "-n", key],
                capture_output=True,
                text=True,
            )

            if result.returncode == 0:
                print(f"{key}: {result.stdout.strip()}")

    for package in (
        "isse",
        "numpy",
        "ase",
        "extxyz",
        "ase-extxyz",
        "nanobind",
    ):
        try:
            print(f"{package}: {version(package)}")

        except PackageNotFoundError:
            print(f"{package}: not installed")

    if RUST_PYTHON.is_file():
        result = subprocess.run(
            [
                str(RUST_PYTHON),
                "-c",
                ("from importlib.metadata import version; print(version('extxyz-ng'))"),
            ],
            capture_output=True,
            text=True,
        )

        if result.returncode == 0:
            print(f"extxyz-ng: {result.stdout.strip()}")


# --------------------------------------------------
# Main
# --------------------------------------------------


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "filename",
        type=Path,
        nargs="?",
        default=FILENAME,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=N_REPEATS,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=N_WARMUP,
    )

    parser.add_argument(
        "--scaling",
        action="store_true",
    )

    parser.add_argument(
        "--worker",
        default=None,
        help=argparse.SUPPRESS,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help=argparse.SUPPRESS,
    )

    args = parser.parse_args()

    filename = args.filename.resolve()

    if not filename.is_file():
        raise FileNotFoundError(filename)

    if args.repeats < 1:
        raise ValueError("Repeats must be positive")

    if args.warmup < 0:
        raise ValueError("Warmup must be non-negative")

    if args.worker is not None:
        worker(
            args.worker,
            filename,
            args.threads,
        )

        return

    print_environment()

    implementations = get_implementations()

    implementations = validate(
        filename,
        implementations,
    )

    results = benchmark_dataset(
        filename,
        implementations,
        args.repeats,
        args.warmup,
    )

    print_results(results)

    save_results(
        results,
        OUTPUT_DIR / "comparison.csv",
    )

    benchmark_indexing(
        filename,
        args.repeats,
    )

    benchmark_random_access(
        filename,
        args.repeats,
    )

    if args.scaling:
        scaling_results = benchmark_scaling(
            filename,
            implementations,
            args.repeats,
            args.warmup,
        )

        save_results(
            scaling_results,
            OUTPUT_DIR / "scaling.csv",
        )


if __name__ == "__main__":
    main()
