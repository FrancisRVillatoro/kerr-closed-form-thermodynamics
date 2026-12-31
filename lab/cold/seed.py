"""Numerical strip determinant at the horizon, by a summed Dirichlet kernel.

Independent of the Jacobi solve, the metric interpolation and all project code.
The scalar is the Hu, Pang and Saskowski formula, before any small-s expansion.
"""
from functools import lru_cache

import mpmath as mp
import numpy as np
from numpy.polynomial.legendre import leggauss
import sympy as sp


@lru_cache(maxsize=1)
def field():
    R, s, x = sp.symbols("R s x", real=True)
    a = sp.sqrt(1 - s*s)
    r = 1 + R
    z = r + sp.I*a*x
    H = r + s*z
    b = 2*(1+s)*z/H**2
    xi = 1-b*(R+s)
    d = 3*a*a*(R-s)*(1-x*x)/(2*H**2)
    T = 1/xi + d*(R+s)/xi**2
    A = (sp.log(1+sp.sqrt(xi))-sp.log(b)/2-sp.log(R+s)/2)/sp.sqrt(xi)
    Z = (-(1+z+z*z)/(4*z**3)+1/(8*(1+s)*z)+(z+1)**2/(8*H*z**2)
         +(-d/(b*xi)-3*T*(1-A))/(6*H**3))
    # Delta Z_rr + w Z_xx by the scalar PDE, differentiated at fixed s.
    F = 3*(r-sp.I*a*x)/z**5 - 2*R*sp.diff(Z,R)+2*x*sp.diff(Z,x)
    return sp.lambdify([R,s,x], [z**(-3),F,Z], modules="numpy", cse=True)


def quad(panels,order):
    z,w = leggauss(order)
    a = np.array(panels[:-1])
    h = np.diff(panels)/2
    return (a[:,None]+h[:,None]*(z+1)).ravel(),(h[:,None]*w).ravel()


def integrate(s,n):
    # Positive x suffices by reflection. Refine both u=0 and the polar corner.
    umax=np.arccosh(1e4/s)
    edge=[0,.003,.03,.15,.45,1]
    u,wu=quad(edge+list(np.linspace(1.,umax,int(np.ceil(umax)))[1:]),n)
    th,wt=quad(edge+[np.pi/2],n)
    x=np.cos(th)
    u=u[:,None]
    S=np.sinh(u)
    K=S*np.arctan(np.sin(th)/S)
    C,F,_=field()(s*np.cosh(u),s,x)
    Zp=field()(s,s,x)[-1]
    Cp=field()(s,s,x)[0]
    def pair(y,z):
        return np.stack((y.real*z.real,y.imag*z.imag))
    I=4/np.pi*np.einsum("i,j,ij,aij->a",wu,wt*np.sin(th),K,pair(C,F))
    W=-4*(1+s)*(pair(Cp,Zp)@(wt*np.sin(th)))
    return I, W


def energies(s):
    # Eq. (E), (D) of the thermodynamic note. Use high precision for E'.
    t=mp.acos(s)
    q=mp.sin(t)
    h=1+s
    P=mp.polyval([1080,-1620,-3228,848,1501,-9],s)
    R=mp.polyval([4,-4,-12,13,13,-18,-1,4,4],s)
    L=mp.log(s/mp.cos(t/2))
    I=mp.clsin(2,mp.pi-2*t)/2-mp.clsin(2,mp.pi-t)
    E=(R/(64*h*q**8)-t*s*(s-1)**2*(s+3)/(32*h*q**9)
       +s*(5-2*s*s)*L/(32*q**10)-3*I/(32*q**11))
    D=(P/(6720*h*q**4)+(16*s**4-12*s**2+1)*t/(40*q**5)
       +(16*s**5-20*s**3+5*s)*L/(20*q**6))
    return (E+D)/2,(E-D)/2


def main():
    mp.mp.dps=48
    print("s    integral_GB    integral_CS    W_GB    W_CS    max_order_change")
    vals=[]
    for s in [.6, np.sqrt(.19), np.sqrt(.0199),1.e-3,1.e-6,1.e-9,1.e-12]:
        I,W=integrate(s,36)
        err=np.max(abs(np.array([I,W])-np.array(integrate(s,24))))
        print("%12.6g"%s,*("% .13g"%v for v in [*I,*W,err]))
        assert err<3e-8,err
        if s>0.1:
            t=mp.mpf(s)
            E=np.array(energies(t),float)
            Ep=np.array([mp.diff(lambda z:energies(z)[j],t) for j in (0,1)],float)
            mu=(s**2*(I+W/(1+s))-(1+s**2)*E+s*(1-s*s)*Ep)/(2*(2-s*s))
            # Use freshly regenerated metric data as comparison only.
            from pathlib import Path
            import csv
            data=Path(__file__).resolve().parents[1]/"axis"/"results"/"mesh.csv"
            if data.exists():
                with data.open() as stream:
                    q=round(np.sqrt(1-s*s),2)
                    metrics=[float(row["mu"]) for row in csv.DictReader(stream)
                             if float(row["q"])==q and row["scheme"]=="factored"
                             and row["order"]=="0" and
                             ((q==0.8 and row["group"]=="table") or
                              (q!=0.8 and row["n"]=="48" and row["l"]=="22" and row["sector"]=="both"))]
                assert len(metrics)==(2 if q==.8 else 1)
                print("  total mass, change from regenerated metric:",sum(mu),sum(mu)-sum(metrics))
                assert abs(sum(mu)-sum(metrics))<1.e-9
            else:
                print("  total mass (no grid loaded):",sum(mu))
        else:
            vals.append(I)
    rates=-np.diff(np.array(vals),axis=0)/np.log(.001)
    print("slope per unit log(1/s), GB CS total")
    for p in rates:
        print(*("%.14g"%v for v in [*p,sum(p)]))
    print("analytic limit",259*np.sqrt(2)/256)
    assert abs(sum(rates[-1])-259*np.sqrt(2)/256)<1.e-6


if __name__=="__main__":
    main()
