from importlib.util import find_spec
from pathlib import Path

import isse
from isse.io import parse_gpumd_dump


def main() -> None:
    filename = Path(__file__).with_name("traj2ps.xyz")
    has_cpp = find_spec("isse._cpp") is not None

    print(f"ISSE path: {isse.__file__}")
    print(f"C++ available: {has_cpp}")

    for backend in ("auto", "python", "cpp"):
        try:
            trajectory = parse_gpumd_dump(filename, backend=backend)
        except ImportError as error:
            if backend != "cpp" or has_cpp:
                raise

            print(f"Backend: {backend:>6} | {error}")
            continue

        frame = trajectory[0]

        print(
            f"Backend: {backend:>6} | "
            f"Frames: {len(trajectory)} | "
            f"Positions: {frame.positions.shape}"
        )


if __name__ == "__main__":
    main()
