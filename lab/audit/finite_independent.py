"""Numerical cross-check of the subtracted determinant integrals.

The inner radial integral is evaluated analytically. The outer one uses
differentiation of the rational generator, not the logarithmic scalar or
its differential equation. Only NumPy and SymPy are needed.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
import sympy as sp

def generate():
    m,z,t,R,x = sp.symbols("m z t R x")
    H=(m+z*(2*t-1))*R+t*(m+z)*(m+z*((1+x)*t-1))
    A=2*(R**2*H.diff(R)**2+(1-x**2)*H.diff(x)**2)/H**3
    f=A.diff(m,2)
    result=(-f/2-z*f.diff(z)/4).subs({m:1,z:sp.I})
    return sp.lambdify([R,x,t],result,modules='numpy',cse=True)

def quadrature(lo,hi,n,panels=1):
    g,w=leggauss(n)
    h=(hi-lo)/(2*panels)
    return ((lo+h*(2*np.arange(panels)[:,None]+1+g)).ravel(),np.tile(h*w,panels))

def pair(C,H):
    return np.stack((C.real*H.real,C.imag*H.imag))

def run(fn,n):
    t,wt=quadrature(0.,65.,n,52)
    t=np.exp(-t)
    wt=wt*t
    theta,wtheta=quadrature(0.,np.pi/2,3*n)
    x=np.sin(theta)
    M=np.cos(theta)
    y=1+1j*x
    F0=pair(y**-3,.25+M*M*(-.25/y**2-.25/y**3+.75/y**4+3/y**5))
    gamma=np.sqrt(2)*np.array([1097.,975.])/2048
    # Integral over u of A(u,M)-M = x*arcsin(x)+M-pi/2.
    # For integral over u of A/(1+cosh u), differentiate w.r.t. M:
    # I'(M) = (pi/2-arccos(M)/sqrt(1-M^2))/M. Integrating by parts
    # in x with Re[(1+ix)^(-3)] = [x/(1+x^2)^2]' gives the second line.
    inner=F0@(wtheta*M*(x*theta+M-np.pi/2))
    inner[0]-=.5*np.dot(wtheta,x*(np.pi*x/2-theta)/(M*(1+x*x)**2))
    inner*=4/np.pi
    logr,wr=quadrature(-30.,10.,n,20)
    outer=np.zeros(2)
    for v,wv in zip(logr,wr):
        R=np.exp(v)
        angular=fn(R,x[:,None],t[None,:]) @ wt
        F=pair((y+R)**-3,angular)
        outer+=wv*((F-int(v<0)*F0)@(wtheta*M*M))
    outer*=4/np.pi
    B=gamma*np.log(2)+inner+outer
    print('order',n,'inner',inner,'outer',outer,'finite',B)
    return B

if __name__=='__main__':
    np.set_printoptions(precision=12)
    f=generate()
    first=run(f,19)
    second=run(f,23)
    print("order difference",second-first)
    if np.max(abs(second-first))>2e-9:
        raise ArithmeticError("Refine the quadrature.")
