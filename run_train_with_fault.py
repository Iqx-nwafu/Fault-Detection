
"""
Train DMOQN with fault (fault_enable=1).

Example:
  python run_train_with_fault.py --nodes Nodes.xlsx --pipes Pipes.xlsx --root J0 --H0 25 --Hmin 0 --out runs/with_fault
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nodes", required=True)
    p.add_argument("--pipes", required=True)
    p.add_argument("--root", default="J0")
    p.add_argument("--H0", type=float, default=25.0)
    p.add_argument("--Hmin", type=float, default=0.0)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("passthrough", nargs=argparse.REMAINDER)
    args = p.parse_args()

    core = Path(__file__).with_name("morl_irrigation_dmoqn_fault_reopt.py")
    cmd = [
        sys.executable, str(core), "train_dmoqn",
        "--nodes", args.nodes,
        "--pipes", args.pipes,
        "--root", args.root,
        "--H0", str(args.H0),
        "--Hmin", str(args.Hmin),
        "--out", args.out,
        "--seed", str(args.seed),
        "--fault_enable", "1",
    ] + args.passthrough

    print("[Run]", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
