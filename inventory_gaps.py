"""Count operator-selectable coordinate gaps in the two published source manifests."""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from propose import proposal


def count_gaps(xyz):
    missing = ~np.isfinite(xyz).all(axis=2) | (xyz[:, :, 0] == -1)
    labels, _ = ndimage.label(missing, structure=np.ones((3, 3), dtype=bool))
    accepted = 0
    for label, (rows, cols) in enumerate(ndimage.find_objects(labels), start=1):
        if rows.stop - rows.start > 9 or cols.stop - cols.start > 9:
            continue
        rr, cc = np.where(labels[rows, cols] == label)
        if len(rr) > 29:
            continue
        try:
            proposal(xyz, int(rr[0]) + rows.start, int(cc[0]) + cols.start)
        except ValueError:
            continue
        accepted += 1
    return accepted


def main():
    root = Path(__file__).resolve().parent
    counts = []
    for manifest in ("sources.json", "sources-replication.json"):
        for record in json.loads((root / manifest).read_text(encoding="utf-8"))["records"]:
            with np.load(root / "public-samples" / record["local"]) as chart:
                counts.append(count_gaps(chart["xyz"]))
    print(json.dumps({"charts": len(counts), "charts_with_gaps": sum(n > 0 for n in counts),
                      "selectable_gaps": sum(counts)}))


if __name__ == "__main__":
    main()
