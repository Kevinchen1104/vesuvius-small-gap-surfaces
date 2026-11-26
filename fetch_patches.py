"""Sample public, manually verified paper surfaces from the organizer's research corpus."""

import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests

HERE = Path(__file__).resolve().parent
BASE = "https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/verified_patches/"
REV = "659e2fadb836d44063ed831d85517154ec852f11"
RAW = "https://raw.githubusercontent.com/ScrollPrize/villa/" + REV
LIMIT = 2 * 1024 * 1024


def read(url, maximum):
    with requests.get(url, stream=True, timeout=(12, 45)) as response:
        response.raise_for_status()
        data = bytearray()
        for block in response.iter_content(65536):
            data.extend(block)
            if len(data) > maximum:
                raise ValueError("File exceeds sample size limit")
        return bytes(data)


def take(name, expected=None):
    url = BASE + quote(name, safe="") + "/"
    try:
        listing = read(url, 128 * 1024).decode()
        names = set(re.findall(r'href="([^"]+)"', listing))
        if not {"x.tif", "y.tif", "z.tif", "meta.json"} <= names:
            return None
        coords = {}
        hashes = {}
        for key in ("x.tif", "y.tif", "z.tif", "mask.tif", "meta.json"):
            if key not in names:
                continue
            data = read(url + key, LIMIT)
            hashes[key] = hashlib.sha256(data).hexdigest()
            if key == "meta.json":
                meta = json.loads(data)
                continue
            a = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if a is None:
                return None
            coords[key] = a
            if key == "x.tif" and (a.ndim != 2 or min(a.shape) < 20 or a.size > 500000):
                return None
        xy = np.stack([coords[k] for k in ("x.tif", "y.tif", "z.tif")], axis=-1)
        valid = np.isfinite(xy).all(axis=-1) & (xy[:, :, 0] != -1) & (xy[:, :, 2] > 0)
        if "mask.tif" in coords:
            mask = coords["mask.tif"]
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            h, w = valid.shape
            if mask.shape[0] % h or mask.shape[1] % w:
                return None
            valid &= (mask.reshape(h, mask.shape[0]//h, w, mask.shape[1]//w) == 255).all(axis=(1, 3))
        if np.count_nonzero(valid) < 256:
            return None
        if expected is not None and hashes != expected:
            raise RuntimeError(f"Source assets have changed for {name}")
        out = HERE / "public-samples" / (hashlib.sha256(name.encode()).hexdigest()[:20] + ".npz")
        np.savez_compressed(out, xyz=xy.astype(np.float32), valid=valid)
        return {"source": url, "patch": name, "local": out.name, "sha256": hashes,
                "dimensions": list(valid.shape), "valid_points": int(valid.sum()), "scale": meta.get("scale")}
    except (ValueError, requests.RequestException) as error:
        return {"skipped": name, "reason": str(error)[:220]}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicate", action="store_true")
    parser.add_argument("--from-manifest", type=Path)
    args = parser.parse_args()
    output = HERE / "public-samples"
    output.mkdir(exist_ok=True)
    baseline_path = HERE / "InpaintSurface.upstream.cpp"
    baseline_path.write_bytes(read(RAW + "/volume-cartographer/core/src/InpaintSurface.cpp", 200000))
    header = HERE / "include/vc/core/util/InpaintSurface.hpp"
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_bytes(read(RAW + "/volume-cartographer/core/include/vc/core/util/InpaintSurface.hpp", 200000))
    if args.from_manifest is not None:
        records = json.loads(args.from_manifest.read_text(encoding="utf-8"))["records"]
        def restore(record):
            result = take(record["patch"], record["sha256"])
            if not result or result.get("local") != record["local"]:
                raise RuntimeError(f"Could not restore {record['patch']}")
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(restore, records))
        print(f"Restored and verified {len(records)} patches")
        raise SystemExit(0)
    page = read(BASE, 40*1024*1024).decode()
    names = set(re.findall(r'href="([A-Za-z0-9][A-Za-z0-9_.-]*)/"', page))
    ordered = sorted(names, key=lambda s: hashlib.sha256(("pherc-screen-01/"+s).encode()).digest())
    records = []
    errors = []
    examined = 0
    first = 160 if args.replicate else 0
    manifest = "sources-replication.json" if args.replicate else "sources.json"
    target = 100 if args.replicate else 30
    with ThreadPoolExecutor(max_workers=3) as pool:
        for start in range(first, min(first + 3 * target + 70, len(ordered)), 12):
            for row in pool.map(take, ordered[start:start+12]):
                examined += 1
                if row and "source" in row:
                    records.append(row)
                elif row:
                    errors.append(row)
            receipt = {"dataset": BASE, "sampling_order": "sha256(pherc-screen-01/ + patch name)",
                       "upstream_revision": REV, "listed": len(names), "examined": examined, "first": first,
                       "records": records, "skipped_responses": errors}
            (HERE / manifest).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(f"Selected {len(records)} of {examined} sampled from {len(names)}", flush=True)
            if len(records) >= target:
                break
