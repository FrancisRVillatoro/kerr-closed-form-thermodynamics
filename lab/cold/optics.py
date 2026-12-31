"""Moving-root and optical checks by independent evaluation of the HPS field.

The derivative formulas here are generated from the exact first-order field.
The near-corner profile does not enter the quadrature or root finding.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
import sympy as sp


def generate():
    R,s,x=sp.symbols("R s x",real=True)
    a=sp.sqrt(1-s*s)
    r=1+R
    g=r+sp.I*a*x
    H=r+s*g
    b=2*(1+s)*g/H**2
    xi=1-(R+s)*b
    A=(sp.log(1+sp.sqrt(xi))-sp.log(b)/2-sp.log(R+s)/2)/sp.sqrt(xi)
    # Cancel the pole multiplying 1/(1-xi) algebraically before evaluation.
    Q=3*a**2*(1-x**2)*(R-s)/(2*H**2)
    T=1/xi+Q*(R+s)/xi**2
    Z=(-(g*g+g+1)/(4*g**3)+1/(8*(1+s)*g)+(g+1)**2/(8*H*g**2)
       +(-Q/(b*xi)-3*T*(1-A))/(6*H**3))
    return sp.lambdify([R,s,x], [g,Z.diff(R),Z.diff(R,2)], "numpy", cse=True)


def profile(x):
    y=1+x*x
    U=1/8-(1-3*x*x)/(2*y**3)
    V=-3*x*np.arctan(x)/4-(3*x**8+4*x**6+16*x**4+36*x*x-3)/(4*y**4)
    W=-3*(1-x*x)**3/(2*y**4)
    return U,V,W


def bisect_positive(f):
    a,b=.4,.5
    assert f(a)<0<f(b)
    for _ in range(50):
        c=(a+b)/2
        if f(c)<0:
            a=c
        else:
            b=c
    return (a+b)/2


def optical(source,s,x,n):
    r=1+s
    d=(1-s*s)*x*x
    l=np.log(2*s)
    grid=np.linspace(l,12,int(np.ceil(12-l))+1)
    z,w=leggauss(n)
    v=(np.exp(grid[:-1,None]+np.diff(grid)[:,None]*(z+1)/2))
    t=1-s+v
    # Compute t-r from the small variables, avoiding loss at the horizon.
    diff=v-2*s
    c=r/(r*r+d)
    cp=(d-r*r)/(r*r+d)**2
    kernel=diff+c*diff**2
    derivative=-1-2*c*diff+cp*diff**2
    S=source(v-s,s,x)
    weight=w*np.diff(grid)[:,None]*v/2
    return np.array([-np.sum(weight*F*S) for F in (kernel,derivative)])


def main():
    jet=generate()

    def source(R,s,x):
        g,z,z2=jet(R,s,x)
        return 2*abs(z)**2-2*np.real(z2/np.conjugate(g)**3)

    x0=bisect_positive(lambda x:profile(x)[0])
    _,V,W=profile(x0)
    slope=6*x0*(1-x0*x0)/(1+x0*x0)**4
    print("R/s, s, displacement/delta, predicted, delta*S at fixed x0, predicted")
    for p in (1,4,50):
        for s in (1e-5,1e-7,1e-9):
            delta=s*(p+1)
            pred=V+W/(p+1)
            x=bisect_positive(lambda t: source(p*s,s,t))
            displacement=(x-x0)/delta
            scaled=delta*source(p*s,s,x0)
            print(p,s,*("%.10g"%z for z in (displacement,-pred/slope,scaled,pred)))
            if s==1e-9:
                assert abs(scaled-pred)<1.e-4
                assert abs(displacement+pred/slope)<1.e-4

    print("x, s, L-U log(delta), Lr-U/delta+B1 log(delta), order differences L and Lr")
    for x in (x0,.7,1.):
        U,V,W=profile(x)
        B1=V+2*U/(1+x*x)
        last=None
        for s in (1e-3,1e-5,1e-7,1e-9):
            h=optical(source,s,x,20)
            err=abs(h-optical(source,s,x,14))
            l=np.log(2*s)
            reg=h-[U*l,U/(2*s)-B1*l]
            print("%.6g"%x,s,*("%.11g"%t for t in [*reg,*err]))
            assert err[0]<5e-9 and err[1]<5e-5
            if s==1e-9:
                assert abs(reg[0]-last[0])<1e-5 and abs(reg[1]-last[1])<1e-3
            last=reg


if __name__=="__main__":
    main()
