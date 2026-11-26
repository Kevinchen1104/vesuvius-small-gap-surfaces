"""Print a proposed repair for one operator-selected small interior tifxyz hole."""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
from scipy import ndimage
from fill_gap import plate_fill


def proposal(xyz, row, col):
    h,w = xyz.shape[:2]
    if not (0 <= row < h and 0 <= col < w):
        raise ValueError("The selected row or column is outside the chart.")
    absent = ~np.isfinite(xyz).all(axis=2) | (xyz[:,:,0] == -1)
    components,_ = ndimage.label(absent,structure=np.ones((3,3)))
    label = components[row,col]
    if label == 0:
        raise ValueError("The selected coordinate already exists.")
    rr,cc = np.where(components==label)
    if len(rr)>29 or np.ptp(rr)>8 or np.ptp(cc)>8:
        raise ValueError("The selected hole exceeds the size range of this pilot.")
    r0,r1,c0,c1=rr.min()-2,rr.max()+3,cc.min()-2,cc.max()+3
    if r0<0 or c0<0 or r1>h or c1>w:
        raise ValueError("A complete two-cell collar is required.")
    region=np.s_[r0:r1,c0:c1]
    target=components[region]==label
    if np.any(absent[region] & ~target):
        raise ValueError("Another missing component interrupts this hole's collar.")
    solved=plate_fill(xyz[region],target)
    return [(int(y),int(x),*solved[y-r0,x-c0]) for y,x in zip(rr,cc)]


def export_patch(source, destination, xyz, rows):
    meta=json.loads((source/"meta.json").read_text(encoding="utf-8"))
    scale=np.asarray(meta.get("scale"),dtype=float)
    if scale.shape!=(2,) or not np.all(np.isfinite(scale) & (scale>0)):
        raise ValueError("The source metadata must specify both chart scales.")
    rr,cc=np.array([r[:2] for r in rows]).T
    r0,c0=int(rr.min()-2),int(cc.min()-2)
    patch=xyz[r0:rr.max()+3,c0:cc.max()+3].astype(np.float32,copy=True)
    for r,c,x,y,z in rows: patch[r-r0,c-c0]=x,y,z
    outmeta=dict(format="tifxyz",type="seg",uuid=destination.name,scale=scale.tolist(),
                 bbox=[patch.min(axis=(0,1)).tolist(),patch.max(axis=(0,1)).tolist()],
                 source=meta.get("uuid",source.name), source_grid_origin=[r0,c0],
                 proposed_source_cells=[list(map(int,r[:2])) for r in rows])
    if destination.exists() or destination.resolve()==source.resolve():
        raise ValueError("Choose a new output directory for the proposed patch.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage=Path(tmp)
        for i,key in enumerate("xyz"):
            if not cv2.imwrite(str(stage/(key+".tif")),patch[:,:,i]):
                raise OSError("Unable to write proposed coordinates.")
        # Keep a source annotation mask intact in the cropped coordinate frame.
        mask_path=source/"mask.tif"
        if mask_path.exists():
            mask=cv2.imread(str(mask_path),cv2.IMREAD_UNCHANGED)
            if mask is None or mask.shape[0]%xyz.shape[0] or mask.shape[1]%xyz.shape[1]:
                raise ValueError("The existing mask does not align with the source grid.")
            sy,sx=mask.shape[0]//xyz.shape[0],mask.shape[1]//xyz.shape[1]
            view=mask[r0*sy:(r0+patch.shape[0])*sy,c0*sx:(c0+patch.shape[1])*sx]
            if not cv2.imwrite(str(stage/"mask.tif"),view): raise OSError("Unable to preserve source mask.")
        (stage/"meta.json").write_text(json.dumps(outmeta,indent=2)+"\n",encoding="utf-8")
        destination.mkdir(exist_ok=False)
        created=[]
        try:
            for member in sorted(stage.iterdir(),key=lambda f:f.name=="meta.json"):
                member.rename(destination/member.name)
                created.append(destination/member.name)
        except OSError:
            for member in created: member.unlink()
            destination.rmdir()
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface",type=Path)
    parser.add_argument("row",type=int)
    parser.add_argument("col",type=int)
    parser.add_argument("--export-patch",type=Path,help="Write a new cropped tifxyz patch for inspection.")
    args=parser.parse_args()
    planes=[]
    for axis in "xyz":
        plane=cv2.imread(str(args.surface/(axis+".tif")),cv2.IMREAD_UNCHANGED)
        if plane is None or plane.ndim!=2:
            parser.error(f"Cannot read a single-channel {axis}.tif")
        planes.append(plane)
    try:
        xyz=np.stack(planes,axis=2)
        rows=proposal(xyz,args.row,args.col)
        if args.export_patch: export_patch(args.surface,args.export_patch,xyz,rows)
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
    out=csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["row","col","proposed_x","proposed_y","proposed_z"])
    out.writerows(rows)


if __name__ == "__main__":
    main()
