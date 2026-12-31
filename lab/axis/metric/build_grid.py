"""Independent refinements. A quadrature order of 0 selects closed HPS data."""
from fields import solve
from pathlib import Path
import numpy as np
from time import perf_counter
import sys
import csv
folder=Path(__file__).resolve().parent
cache=folder/'cache'
data=folder/'results'
def jobs():
    for ch in ['GB','CS']:
        for j in range(1,10):
            # Two independent source representations for every table row.
            yield (j/10,36,19,ch,0)
            yield (j/10,36,19,ch,100)
    for a,ch in [(.9,'both'),(.99,'both'),(.9,'GB'),(.9,'CS'),(.8,'GB')]:
        for n in (16,24,32,40,48):
            yield a,n,22,ch,0
        for ell in (6,10,14,18,22):
            yield a,48,ell,ch,0
        for t in (8,16,32,64,128):
            yield a,48,22,ch,t
    for ch in ['GB','CS','both']:
        yield .9,40,18,ch,64
    for a in [0.,.5,.95,.98,.995]:
        yield a,40,20,'both',0
        yield a,40,20,'both',128

def filename(j):
    a,n,l,sector,order=j
    return cache/f"{round(1000*a)}_{sector}_{n}_{l}_{order}.npz"
def load(j):
    with np.load(filename(j)) as d:
        return {k:d[k].item() if not d[k].ndim else d[k] for k in d.files}
def run():
    cache.mkdir(exist_ok=True)
    data.mkdir(exist_ok=True)
    todo=list(dict.fromkeys(jobs()))
    batch=int(sys.argv[1]) if len(sys.argv)>1 else 0
    count=int(sys.argv[2]) if len(sys.argv)>2 else 1
    for i,j in enumerate(todo):
        if i%count!=batch: continue
        t=perf_counter()
        if not filename(j).exists():
            out=solve(*j)
            assert all(np.isfinite(v).all() for k,v in out.items() if k!='sector')
            np.savez(filename(j),**out)
        print(i,j,round(perf_counter()-t,2),flush=True)

if __name__=='__main__':run()
