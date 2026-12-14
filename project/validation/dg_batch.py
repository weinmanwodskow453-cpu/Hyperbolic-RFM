"""Reproduce all rows of the DG study."""

import torch

from validation.dg_study import experiment


def configs():
    for case in ("fan1", "shock1", "burg1", "burg2"):
        two = case.endswith("2")
        for n in (16, 32, 64) if two else (64, 128, 256):
            for method in ("fv", "p1", "rf", "filtered"):
                if two and method == "filtered" and n != 32:
                    continue
                seeds = range(100, 103 if two else 105) if method in ("filtered", "rf") else [100]
                for seed in seeds:
                    yield case, n, method, seed, 1.0
        if not two:
            for seed in range(100, 105):
                yield case, 128, "rf", seed, 0.4
    for case in ("box1", "sod1", "box2", "contact2"):
        for n in (128, 256) if case.endswith("1") else (32,):
            for method in ("fv", "p1", "rf"):
                yield case, n, method, 100, 1.0


if __name__ == "__main__":
    torch.set_num_threads(1)
    for i, args in enumerate(configs(), 1):
        r = experiment(*args, save=True)
        if i % 10 == 0:
            print(i, args, r["L1"][0], flush=True)
