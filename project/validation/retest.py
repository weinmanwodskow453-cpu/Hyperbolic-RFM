"""Repeat jump cases with the same weak tests and tolerances."""

import json

import numpy as np
import torch

from hyperrfm.paths import DATA
from validation.benchmarks import run

CASES = ("box1", "burg1", "sod1", "box2", "burg2", "contact2")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--ridge", type=float, default=0.1)
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--refined", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = (
        DATA
        / "retest"
        / (f"{args.seed}_{args.ridge:g}_{args.factor}" + ("_fine" if args.refined else ""))
    )
    out.mkdir(exist_ok=True, parents=True)
    for case in args.cases or CASES:
        if case not in CASES:
            raise ValueError(case)
        n = (256 if case.endswith("1") else 96) * args.factor
        row, z, u, ref = run(case, seed=args.seed, jump_n=n, ridge=args.ridge, refined=args.refined)
        print(case, row["flags"], row["predictor_L1"][0], row["L1"][0], flush=True)
        (out / (case + ".json")).write_text(json.dumps(row, indent=2, allow_nan=False))
        np.savez_compressed(out / (case + ".npz"), z=z.numpy(), u=u.numpy(), ref=ref.numpy())


if __name__ == "__main__":
    main()
