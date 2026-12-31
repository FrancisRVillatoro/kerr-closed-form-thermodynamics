import sys
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import numpy as np
from numpy.polynomial import chebyshev as ch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"lab"/"axis"/"metric"))
from regular import solve_regular
import metric as m
def evaluate(t,v):
    return ch.chebvander(2*np.asarray(t)**2-1,len(v)-1)@v
def quad(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return (x+1)/2,w/2
