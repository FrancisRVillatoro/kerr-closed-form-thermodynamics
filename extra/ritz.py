"""Independent Galerkin verification of E_i and dE_i/ds. No previous modules."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
from scipy.special import roots_legendre
from scipy.linalg import solve
from numpy.polynomial.legendre import legvander
import mpmath as mp
import csv
mp.mp.dps=75
def published(s,sign):
    h=1+s
    q=mp.sqrt(1-s*s)
    v=mp.acos(s)
    L=mp.log(s/mp.cos(v/2))
    I=mp.im(mp.polylog(2,-mp.exp(-2j*v))/2-mp.polylog(2,-mp.exp(-1j*v)))
    R=mp.polyval([4,-4,-12,13,13,-18,-1,4,4],s)
    P=mp.polyval([1080,-1620,-3228,848,1501,-9],s)
    E=R/(64*h*q**8)-s*(s-1)**2*(s+3)*v/(32*h*q**9)+s*(5-2*s*s)*L/(32*q**10)-3*I/(32*q**11)
    D=P/(6720*h*q**4)+(16*s**4-12*s**2+1)*v/(40*q**5)+(16*s**5-20*s**3+5*s)*L/(20*q**6)
    return (E+sign*D)/2

def ritz(s,n,L):
    h=1+s
    q=np.sqrt(1-s*s)
    y,w=roots_legendre(2*n+7)
    t=(1+y)/2
    w=w/2
    x,a=roots_legendre(2*L+19)
    j=np.arange(n)
    v=legvander(y,n-1)
    d=2*(np.roll(v,1,axis=1)-v*y[:,None])*j/(1-y[:,None]**2)
    g=(1-t)*(h-(1-s)*t)
    def gram(b,z):
        return b.T@(z[:,None]*b)
    R=gram(d,w*t*t*g)+gram(v,2*w*t*(1-(1-s)*t))
    Rs=gram(d,w*t*t*(1-t*t))+gram(v,2*w*t*t)
    H=np.diag(1/(2*j+1))
    u=np.outer(t,x)
    z=h+1j*q*u
    zs=1-1j*s/q*u
    F=3*h*(w*t**3)[:,None]*z.conj()/z**5
    Fs=F*(1/h+zs.conj()/z.conj()-5*zs/z)
    W=a[:,None]*legvander(x,L)*np.sqrt(np.arange(L+1)+0.5)
    b=v.T@F@W
    bs=v.T@Fs@W
    res=np.zeros((2,2))
    for ell in range(L+1):
        alpha=ell*(ell+1)
        p=ell%2
        B=b[:,ell].imag if p else b[:,ell].real
        Bs=bs[:,ell].imag if p else bs[:,ell].real
        z=solve(R+h*alpha*H,B,assume_a='pos')
        res[p]+=np.array([B@z,2*(Bs@z)-z@(Rs+alpha*H)@z])
    return res
with open('ritz.csv','w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['s','n','L','sector','energy','derivative','abs_E_error','abs_Es_error'])
    for s0 in ['0.9997','0.953','0.731','0.417','0.197','0.058','0.017','0.0043','0.0013']:
        s=mp.mpf(s0)
        ref=np.array([[float(published(s,k)),float(mp.diff(lambda t:published(t,k),s))] for k in (1,-1)])
        for n,L in [(16,16),(40,32),(96,52),(192,62)]:
            approx=ritz(float(s),n,L)
            gap=np.abs(approx-ref)
            for i,C in enumerate(('GB','CS')):
                out.writerow([s0,n,L,C,*approx[i],*gap[i]])
        print(s0, 'max errors by quantity', *gap.max(axis=0))
        assert gap[:,0].max()<1.e-10 and gap[:,1].max()<1.e-7
