"""Render a small private CT cross-section through one genuine coordinate gap."""
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from scipy.ndimage import map_coordinates
from propose import proposal

HERE=Path(__file__).resolve().parent
BASE="https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2/"
PATCH="121744c751f5cf0b93e0.npz"


def volume_for(points):
    zyx=points[...,::-1].reshape(-1,3)
    lo=np.floor(zyx.min(0)).astype(int)//128
    hi=(np.ceil(zyx.max(0)).astype(int)+1)//128
    count=int(np.prod(hi-lo+1))
    if count>48:
        raise ValueError(f"Window too large: {count} chunks")
    volume=np.zeros(tuple((hi-lo+1)*128),np.uint8)
    receipt={}
    directory=HERE/"ct-cache"
    directory.mkdir(exist_ok=True)
    for ix in itertools.product(*(range(l,h+1) for l,h in zip(lo,hi))):
        key="/".join(map(str,ix))
        cache=directory/("-".join(map(str,ix))+".raw")
        if not cache.exists():
            res=requests.get(BASE+key,timeout=(10,35))
            res.raise_for_status()
            if len(res.content)!=128**3:
                raise ValueError("Unexpected chunk size")
            cache.write_bytes(res.content)
        blob=cache.read_bytes()
        receipt[key]=hashlib.sha256(blob).hexdigest()
        start=(np.array(ix)-lo)*128
        volume[tuple(slice(i,i+128) for i in start)]=np.frombuffer(blob,np.uint8).reshape((128,)*3)
    def sample(xyz):
        coords=(xyz[...,::-1] - lo*128).transpose((xyz.ndim-1,*range(xyz.ndim-1)))
        return map_coordinates(volume.astype(np.float32),coords,order=1,mode="nearest")
    return sample,receipt


def main():
    with np.load(HERE/"public-samples"/PATCH) as data:
        xyz=data["xyz"].astype(float)
    fill=proposal(xyz,15,63)
    for r,c,x,y,z in fill: xyz[r,c]=(x,y,z)
    rr,cc=np.array([(r,c) for r,c,*_ in fill]).T
    r0,c0=rr.min()-2,cc.min()-2
    chart=xyz[r0:rr.max()+3,c0:cc.max()+3]
    mask=np.zeros(chart.shape[:2],float)
    mask[rr-r0,cc-c0]=1
    normals=np.cross(np.gradient(chart,axis=0),np.gradient(chart,axis=1))
    normals/=np.linalg.norm(normals,axis=-1,keepdims=True)
    ys=np.linspace(0,chart.shape[0]-1,(chart.shape[0]-1)*20+1)
    xs=np.linspace(0,chart.shape[1]-1,(chart.shape[1]-1)*20+1)
    y,x=np.meshgrid(ys,xs,indexing="ij")
    def interp(arr,q):
        return np.stack([map_coordinates(arr[:,:,j],q,order=1) for j in range(3)],axis=-1)
    flat=interp(chart,[y,x])
    row=int(np.median(rr))-r0
    ctr=interp(chart,[np.full_like(xs,row),xs])
    normal=interp(normals,[np.full_like(xs,row),xs])
    normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    offset=np.linspace(-18,18,145)
    cross=ctr[None,:,:]+offset[:,None,None]*normal[None,:,:]
    sample,receipts=volume_for(np.concatenate((flat.reshape(-1,3),cross.reshape(-1,3))))
    surface,section=sample(flat),sample(cross)
    if np.ptp(surface)==0 or np.ptp(section)==0:
        raise ValueError("The selected CT region has constant intensity.")
    fig,(a,b)=plt.subplots(1,2,figsize=(10.4,4.2),layout="constrained")
    a.imshow(surface,cmap="gray",origin="lower",extent=[xs.min()+c0,xs.max()+c0,ys.min()+r0,ys.max()+r0],
             vmin=np.percentile(surface,2),vmax=np.percentile(surface,98),aspect="equal")
    a.contour(np.arange(chart.shape[1])+c0,np.arange(chart.shape[0])+r0,mask,levels=[.5],colors=["#ffb136"],linewidths=1)
    a.axhline(row+r0,color="#60d9ef",lw=1,ls="--")
    a.set(title="CT sampled along the proposed sheet",xlabel="Chart column",ylabel="Chart row")
    b.imshow(section,origin="lower",cmap="gray",aspect="auto",extent=[xs.min()+c0,xs.max()+c0,-18,18],
             vmin=np.percentile(section,1),vmax=np.percentile(section,99))
    target=map_coordinates(mask,[np.full_like(xs,row),xs],order=0)>.5
    b.plot(xs+c0,np.where(target,0,np.nan),color="#ffb136",lw=2,label="Proposed")
    b.plot(xs+c0,np.where(~target,0,np.nan),color="#60d9ef",lw=1,label="Observed")
    b.set(title=f"Cross-section through chart row {row+r0}",xlabel="Chart column",ylabel="Normal offset (9.6 µm voxels)")
    b.legend(loc="upper right",fontsize=8)
    fig.suptitle("PHercParis4   |   Local CT evidence at a 24-vertex gap",fontsize=13)
    fig.savefig(HERE/"ct-inspection.png",dpi=160)
    plt.close(fig)
    (HERE/"ct-inspection.json").write_text(json.dumps(dict(source=BASE,patch=PATCH,selection=[15,63],
        proposed=len(fill),surface_range=[float(surface.min()),float(surface.max())],chunks=receipts),indent=2)+"\n")
    print(f"Rendered {len(fill)} proposed points over {len(receipts)} directly sampled CT chunks.")


if __name__=="__main__":
    main()
