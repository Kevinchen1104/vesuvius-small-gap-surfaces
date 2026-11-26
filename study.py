"""Deterministic, spatially separated artificial-hole study on observed surface grids."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from scipy import linalg, ndimage

from fill_gap import plate_fill
from reference import build_problem, reference_fill

HERE = Path(__file__).resolve().parent
METHODS = ("harmonic", "vc3d_objective", "plate")


def harmonic(xyz, gap):
    rr, cc = np.where(gap)
    ids = np.full(gap.shape, -1)
    ids[gap] = np.arange(len(rr))
    a = 4 * np.eye(len(rr))
    b = np.zeros((len(rr), 3))
    for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
        yy, xx = rr+dr, cc+dc
        inside = gap[yy, xx]
        a[np.where(inside)[0], ids[yy[inside], xx[inside]]] -= 1
        b[~inside] += xyz[yy[~inside], xx[~inside]]
    result = xyz.copy()
    result[gap] = linalg.solve(a, b, assume_a="pos")
    return result


def sanity():
    rr, cc = np.mgrid[-4:5, -5:6]
    xyz = np.stack((3+2.*rr, -5.+cc, 7.-rr+cc*.25), axis=-1)
    gap = rr**2 + cc**2 <= 4
    observation = xyz.copy()
    observation[gap] = np.nan
    np.testing.assert_allclose(plate_fill(observation, gap), xyz, atol=1e-11)
    dirty = observation.copy()
    dirty[gap] = -721
    np.testing.assert_array_equal(plate_fill(dirty, gap), plate_fill(observation, gap))
    seed, obj, _ = build_problem(observation, gap, 2.)
    rng = np.random.default_rng(142)
    seed = seed + rng.normal(0,.07,len(seed))
    v = rng.normal(size=len(seed))
    np.testing.assert_allclose(obj(seed, True) @ v, (obj(seed+1e-6*v)-obj(seed-1e-6*v))/2e-6,
                               atol=1e-6, rtol=1e-5)


def make_cases(replication=False):
    path = HERE / ("sources-replication.json" if replication else "sources.json")
    records = json.loads(path.read_text())["records"]
    records.sort(key=lambda row: hashlib.sha256(("split-1/" + row["local"]).encode()).digest())
    occupied = []
    if replication:
        for _, _, original, _ in make_cases():
            occupied.append((np.array(original["xyz"]), original["footprint_radius"]))
    cases = []
    for rec in records:
        with np.load(HERE/"public-samples"/rec["local"]) as patch:
            xyz, valid = patch["xyz"], patch["valid"]
        i = len(cases)
        kind = ("disk", "slit", "wide_disk")[i % 3]
        ry, rx = {"disk": (2,2), "slit": (1,4), "wide_disk": (3,3)}[kind]
        if i % 2:
            ry, rx = rx, ry
        hh, hw = ry+2, rx+2
        solid = ndimage.minimum_filter(valid.astype(np.uint8), size=(2*hh+1, 2*hw+1),
                                       mode="constant", cval=0)
        candidates = np.argwhere(solid)
        rng = np.random.default_rng(int(rec["local"][:12],16))
        for trial in rng.permutation(len(candidates)):
            r, c = candidates[trial]
            block = xyz[r-hh:r+hh+1,c-hw:c+hw+1].astype(float)
            center = xyz[r,c].astype(float)
            radius = np.max(np.linalg.norm(block-center, axis=-1))
            if any(np.linalg.norm(center-other) <= radius+other_radius+20
                   for other,other_radius in occupied):
                continue
            occupied.append((center, radius))
            rr,cc = np.mgrid[-hh:hh+1,-hw:hw+1]
            gap = (rr/ry)**2 + (cc/rx)**2 <= 1
            descriptor = dict(patch=rec["patch"], local=rec["local"], center=[int(r),int(c)],
                              xyz=center.tolist(), footprint_radius=float(radius), shape=kind,
                              hidden=int(gap.sum()), split="replication" if replication else ("development" if i < 6 else "holdout"))
            cases.append((block, gap, descriptor, 1/float(rec["scale"][0])))
            break
    return cases


def measure(pred, truth, gap):
    np.testing.assert_array_equal(pred[~gap], truth[~gap])
    diff = pred[gap]-truth[gap]
    rr,cc = np.where(gap)
    n = np.cross(truth[rr+1,cc] - truth[rr-1,cc], truth[rr,cc+1] - truth[rr,cc-1])
    length = np.linalg.norm(n, axis=1)
    if np.any(length < 1e-10):
        raise ValueError("Cannot define a reference normal on this chart")
    normal = np.einsum("ij,ij->i", n / length[:,None], diff)
    return dict(rmse=float(np.sqrt(np.mean(np.sum(diff**2,axis=1)))),
                normal_rmse=float(np.sqrt(np.mean(normal**2))))


def summarize(rows):
    summary = {}
    rng = np.random.default_rng(865255)
    for metric in ("rmse", "normal_rmse"):
        scores = np.array([[row["results"][m][metric] for m in METHODS] for row in rows])
        diffs = scores[:,1] - scores[:,2]
        draws = rng.choice(diffs, (12000, len(diffs)), replace=True).mean(axis=1)
        summary[metric] = dict(mean_per_patch=dict(zip(METHODS,scores.mean(axis=0).tolist())),
                               wins_over_reference=int((diffs>0).sum()),
                               reference_minus_plate_mean=float(diffs.mean()),
                               paired_95pct_interval=np.percentile(draws,[2.5,97.5]).tolist())
    return summary


def run(split):
    sanity()
    cases = make_cases(replication=split=="replication")
    rows = []
    for truth, gap, info, unit in cases:
        if info["split"] != split:
            continue
        observed = truth.copy()
        observed[gap] = np.nan
        ref, diagnostics = reference_fill(observed, gap, unit)
        estimates = (harmonic(observed,gap), ref, plate_fill(observed,gap))
        # Physical coordinates are needed only for the non-overlap check in make_cases.
        # Save case identifiers and statistics, so the results can be shared on their own.
        record = {k: v for k, v in info.items() if k != "xyz"}
        record["results"] = {m:measure(v,truth,gap) for m,v in zip(METHODS,estimates)}
        record["reference_solver"] = diagnostics
        rows.append(record)
    result = dict(split=split, available=len(cases), evaluated=len(rows), patches=rows,
                  hidden_vertices=sum(row["hidden"] for row in rows), summary=summarize(rows))
    (HERE/(split+".json")).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="patches"},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["development", "holdout", "replication"], required=True)
    run(parser.parse_args().split)
