"""Independent residual: metric in BL coordinates (linearized via complex step)
versus HPS scalar and the full four-dimensional curvature source.
No reduction, strip equations, quadrature kernel, or response identities are
used to calculate the target Ricci tensor. M=1 and physical spin a>=0.
"""
import numpy as np
from itertools import permutations
from pathlib import Path
import csv
from mpmath import mp
from numpy.polynomial import chebyshev as cheb


def hps(s,r,x):
    # Hu, Pang and Saskowski arXiv:2612.06924 (2.21),(2.26)-(2.27)
    # xi uses 2*r_plus*(r-r_minus)*Gamma, NOT 2*r+(r-r_minus)*Gamma.
    a=mp.sqrt(1-s*s)
    if a==0:
        return -1/(8*r)-1/(8*r**2)-1/(6*r**3)
    w=1-x*x
    z=r+mp.j*a*x
    H=r+s*z
    delta=(r-1-s)*(r-1+s)
    xi=1-2*(1+s)*(r-1+s)*z/H**2
    if abs(xi)<mp.mpf('.01'):
        # 5*k/(2*k+3) for k>=2 after taking out xi^2
        f=(mp.mpf(5)/2)*(
            1/(1-xi)-mp.mpf(3)/5*mp.hyp2f1(1,mp.mpf(5)/2,mp.mpf(7)/2,xi))
    else:
        f=5/(2*xi**2)*(3+xi/(1-xi)-3*mp.atanh(mp.sqrt(xi))/mp.sqrt(xi))
    return (-(z*z+z+1)/(4*z**3)+1/(8*(1+s)*z)+(z+1)**2/(8*H*z**2)
            +(1/(1-xi)-(2*xi+3*a*a*delta*w/H**2)*f/5)/(6*H**3))


def scalar_data(a,r,x,sector='both'):
    with mp.workdps(48):
        r,x,a=map(mp.mpf,[r,x,a])
        s=mp.sqrt(1-a*a)
        H=lambda t,u:hps(s,t,u)
        z,zr,zx,zrr,zxx,zrx=[mp.diff(H,(r,x),d) for d in [(0,0),(1,0),(0,1),(2,0),(0,2),(1,1)]]
        gamma=r+mp.j*a*x
        defect=((r*r-2*r+a*a)*zrr+2*(r-1)*zr+(1-x*x)*zxx-2*x*zx
                -3*gamma.conjugate()/gamma**5)
        assert abs(defect)<mp.mpf("1e-39"),defect
    row=np.array(list(map(complex,[z,zr,zx,zrr,zxx,zrx])))
    if sector=='GB':
        return row.real.astype(complex)
    if sector=='CS':
        return 1j*row.imag
    return row


class Jet:
    """Second-order jets in r,x stored as value, gradient and Hessian."""
    def __init__(self,c,d=None,H=None):
        self.c=c
        self.d=np.zeros(2) if d is None else np.array(d)
        self.H=np.zeros((2,2)) if H is None else np.array(H)
    def __add__(self,z):
        if not isinstance(z,Jet): z=Jet(z)
        return Jet(self.c+z.c,self.d+z.d,self.H+z.H)
    __radd__=__add__
    def __neg__(self):
        return Jet(-self.c,-self.d,-self.H)
    def __sub__(self,z):
        return self+(-z)
    def __rsub__(self,z):
        return z+(-self)
    def __mul__(self,z):
        if not isinstance(z,Jet): z=Jet(z)
        cp=np.outer(self.d,z.d)
        return Jet(self.c*z.c,self.c*z.d+z.c*self.d,self.c*z.H+z.c*self.H+cp+cp.T)
    __rmul__=__mul__
    def inv(self):
        return Jet(1/self.c,-self.d/self.c**2,2*np.outer(self.d,self.d)/self.c**3-self.H/self.c**2)
    def __truediv__(self,z):
        return self*(z.inv() if isinstance(z,Jet) else 1/z)
    def __rtruediv__(self,z):
        return z*self.inv()


def reconstruct(row,r,x,eps):
    a=float(row['a'])
    s=np.sqrt(1-a*a)
    t0=1+s
    n,l=row['n'],row['l']
    tv=2*t0/row['r'].ravel()-1
    xv=row['x'].ravel()
    V=np.linalg.inv(cheb.chebvander(tv,n-1))
    W=np.linalg.inv(cheb.chebvander(xv,2*l-1)[:,::2])
    def poly(z,N):
        p=[Jet(1),z]
        for j in range(2,N):
            p.append(2*z*p[-1]-p[-2])
        return p
    r=Jet(r,[1.,0.]);x=Jet(x,[0.,1.])
    t=t0/r
    tvs=poly(2*t-1,n)
    xvs=poly(x,2*l)[::2]
    def field(name):
        # omega, like the three other fields, vanishes at infinity.
        c=V@(row[name]*row['r']/t0)@W.T
        return t*sum(tvs[i]*sum(float(c[i,j])*xvs[j] for j in range(l)) for i in range(n))
    e,f,v,o=map(field,['e','f','v','omega'])
    d=r*r-2*r+a*a; w=1-x*x; S=r*r+a*a*x*x; H=r*r+a*a
    N=H*H-a*a*d*w
    X=w*N/S*(1+eps*f)
    Om=2*a*r/N+eps*o
    rho2=d*w*(1+2*eps*e)
    base=S*(1+2*eps*v)
    items={(0,0):-rho2/X+X*Om*Om,(0,3):-X*Om,(3,0):-X*Om,
           (3,3):X,(1,1):base/d,(2,2):base/w}
    g=np.zeros((4,4),complex); dg=np.zeros((4,4,4),complex); ddg=np.zeros((4,4,4,4),complex)
    for (i,j),val in items.items():
        g[i,j]=val.c
        dg[1:3,i,j]=val.d
        ddg[1:3,1:3,i,j]=val.H
    return g,dg,ddg


def curvature(g,dg,ddg):
    inv=np.linalg.inv(g)
    conn=(dg.transpose(2,0,1)+dg.transpose(2,1,0)-dg)/2
    # R_{ijkl}=1/2(g_il,jk+g_jk,il-g_ik,jl-g_jl,ik)+connection products.
    R=(ddg.transpose(2,0,1,3)+ddg.transpose(0,2,3,1)
       -ddg.transpose(2,0,3,1)-ddg.transpose(0,2,1,3))/2
    R+=np.einsum('mn,mil,njk->ijkl',inv,conn,conn)-np.einsum('mn,mik,njl->ijkl',inv,conn,conn)
    return inv,np.einsum('ij,jkl->ikl',inv,conn),R,np.einsum('ik,ijkl->jl',inv,R)


def check_point(row,r,x):
    a=float(row['a'])
    step=1e-20
    g,g1,g2=reconstruct(row,r,x,1j*step)
    inv,conn,R,Ric=curvature(g,g1,g2)
    assert np.max(abs(Ric.real))<5e-10
    lhs=Ric.imag/step
    inv,conn,R=inv.real,conn.real,R.real
    eps=np.zeros((4,4,4,4))
    S=r*r+a*a*x*x
    for p in permutations(range(4)):
        eps[p]=(-1)**sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))*S
    dual=np.einsum('ijmn,mu,nv,uvkl->ijkl',eps,inv,inv,R,optimize=True)/2
    z,zr,zx,zrr,zxx,zrx=scalar_data(a,r,x,row['sector'])
    grad=np.array([0,zr,zx,0])
    hess=-np.einsum('kij,k->ij',conn,grad)
    hess[1:3,1:3]+=np.array([[zrr,zrx],[zrx,zxx]])
    rhs=2*np.outer(grad,grad.conj()).real+np.einsum('icjd,cd->ij',R+1j*dual,inv@hess@inv).real
    d=r*r-2*r+a*a
    k=np.array([(r*r+a*a)/d,-1,0,a/d])
    direct=2*abs(zr)**2-2*(zrr/(r-1j*a*x)**3).real
    assert abs(k@rhs@k-direct)<2e-8*(1+abs(direct)),(k@rhs@k,direct)
    return np.max(abs(lhs-rhs)),np.max(abs(rhs)),abs(k@(lhs-rhs)@k)


if __name__=="__main__":
    from metric import solve_metric
    with (Path(__file__).resolve().parents[1]/'results'/'off_grid.csv').open('w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(["q","sector","n","l","max_component_error","max_component_source","max_null_error"])
        for a,sector in [(0.,'both'),(.5,'both'),(.8,'GB'),(.9,'CS'),(.9,'both'),(.99,'both')]:
            for n in [16,28,40]:
                row=solve_metric(a,n,n//2,sector,order=144)
                vals=[check_point(row,1+np.sqrt(1-a*a)+y,x) for y,x in [(.14,.28),(.43,-.54),(.87,.75),(1.85,.098),(3.25,.62)]]
                data=[a,sector,n,n//2,*np.max(vals,axis=0)]
                w.writerow(data); print(*data,flush=True)
                if n==40: assert data[4]<1e-6,data
