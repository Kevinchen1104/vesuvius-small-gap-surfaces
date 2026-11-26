"""Generate blinded native inputs and compare the unmodified C++ tool on identical holes."""
import argparse
import json
import numpy as np
from study import HERE, make_cases, measure
from fill_gap import plate_fill


def inputs(path):
    with path.open("w",encoding="ascii") as out:
        for split in (False,True):
            for xyz,gap,_,unit in make_cases(split):
                blinded=xyz.copy()
                blinded[gap]=-1
                out.write(f"{gap.shape[0]} {gap.shape[1]} {unit:.12g}\n")
                np.savetxt(out,blinded.reshape(-1,3),fmt="%.10g")


def score(path):
    report={}
    with path.open() as f:
        for split in (False,True):
            cases=make_cases(split)
            for xyz,gap,info,_ in cases:
                filled=int(f.readline())
                assert filled==gap.sum()
                points=np.loadtxt([f.readline() for _ in range(gap.size)]).reshape(xyz.shape)
                # The native source returns float32, and the text writer prints ten significant digits.
                points=points.astype(np.float32).astype(float)
                original=measure(points,xyz,gap)
                masked=xyz.copy()
                masked[gap]=np.nan
                candidate=measure(plate_fill(masked,gap),xyz,gap)
                report.setdefault(info["split"],[]).append(dict(patch=info["patch"],reference=original,plate=candidate))
        if f.read().strip():
            raise ValueError("Unexpected trailing native cases")
    rng=np.random.default_rng(865255)
    totals={}
    for key,rows in report.items():
        d=np.array([r["reference"]["rmse"]-r["plate"]["rmse"] for r in rows])
        ci=np.percentile(rng.choice(d,(12000,len(d))).mean(axis=1),[2.5,97.5])
        totals[key]=dict(patches=len(d),wins=int((d>0).sum()),native_mean=float(np.mean([r["reference"]["rmse"] for r in rows])),
                         plate_mean=float(np.mean([r["plate"]["rmse"] for r in rows])),mean_difference_95pct=ci.tolist())
    (HERE/"native-results.json").write_text(json.dumps(dict(summary=totals,patches=report),indent=2)+"\n")
    print(json.dumps(totals,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","score"])
    args=parser.parse_args()
    if args.action=="prepare": inputs(HERE/"native-input.txt")
    else: score(HERE/"native-output.txt")
