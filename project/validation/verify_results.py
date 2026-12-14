"""Verify a full rerun and independently recompute errors from saved fields."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from hyperrfm.paths import DATA, OUTPUT
from validation.reproduce import ROOT


def read_csv(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def check_run():
    manifest = json.loads((OUTPUT/"logs/manifest.json").read_text())
    for section in ("source","files"):
        for name, expected in manifest[section].items():
            root = ROOT if section=="source" or OUTPUT.is_relative_to(ROOT) else OUTPUT
            path = root/name
            if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                raise ValueError(f"Changed {section}: {path}")
    counts = {"weak":0,"lift":0,"dg":0,"modes":0}
    fields = 0
    for path in DATA.rglob("*.json"):
        row = json.loads(path.read_text())
        section = path.relative_to(DATA).parts[0]
        group = {"retest":"lift","dg_results":"dg"}.get(section,"weak")
        counts[group] += 1
        if not np.isfinite(row["L1"]).all():
            raise ValueError(path)
        npz = path.with_suffix(".npz")
        if npz.exists():
            with np.load(npz) as saved:
                err = abs(saved["u"]-saved["ref"])
                np.testing.assert_allclose(err.mean(0),row["L1"],rtol=1e-10,atol=1e-12)
                np.testing.assert_allclose(err.max(0),row["Linf"],rtol=1e-10,atol=1e-12)
            fields += 1
    directory = DATA/"mode_results"
    modes = read_csv(directory/"study.csv")
    counts["modes"] = len(modes)
    if counts!={"weak":21,"lift":18,"dg":159,"modes":415}:
        raise ValueError(f"Incomplete or extra configurations: {counts}")
    for r in modes:
        if r["seed"]=="100" and r["n"]=="128":
            with np.load(directory/(r["case"]+"_"+r["method"]+".npz")) as s:
                err = abs(s["u"]-s["truth"])
                np.testing.assert_allclose([err.mean(),err.max()],[float(r["L1"]),float(r["Linf"])],
                                           rtol=1e-10,atol=1e-12)
            fields += 1
    for r in read_csv(directory/"means.csv"):
        values = [float(s["L1"]) for s in modes if all(r[k]==s[k] for k in ("case","method","n"))]
        np.testing.assert_allclose(np.mean(values),float(r["L1"]),rtol=1e-12)
    status = dict(counts=counts,records=sum(counts.values()),fields_checked=fields,
                  hashes_checked=len(manifest["files"])+len(manifest["source"]),
                  completed=manifest["end"])
    (OUTPUT/"logs/verified.json").write_text(json.dumps(status,indent=2))
    print(status)


if __name__=="__main__":
    check_run()
