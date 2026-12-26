from pathlib import Path

import isse
from isse.io import read_extxyz


def main() -> None:
    filename = Path(__file__).with_name("traj2ps.xyz")
    print(f"ISSE path: {isse.__file__}")

    trajectory = read_extxyz(filename)
    print(f"Frames: {len(trajectory)} | Positions: {trajectory[0].positions.shape}")


if __name__ == "__main__":
    main()
