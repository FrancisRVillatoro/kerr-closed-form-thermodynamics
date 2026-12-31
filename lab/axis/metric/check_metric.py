"""Off-grid four-dimensional Ricci and Wald checks.
Run: OPENBLAS_NUM_THREADS=1 python check_metric.py
No external data files. Quadratic-order checks use alpha'^2 units.
"""
from pathlib import Path
import itertools, math, csv
import numpy as np
from mpmath import mp
from metric import nodes, polys, scalar, solve_metric, metric_at

def jets(g,r0,x0):
    """Cauchy differentiation of 4D metric in background (t,r,x,phi).
    Independently samples the Chebyshev interpolant on complex circles.
    """
    a,n,l=g['a'],g['n'],g['l']
    b=1+np.sqrt(1-a*a)
    z=np.exp(2j*np.pi*np.arange(20)/20)
    dr,dx=.06*(r0-b),.06*(1-abs(x0))
    r=r0+dr*z[:,None]; x=x0+dx*z[None,:]
    t=b/r[:,0]
    radial=(t[:,None]*polys(2*t-1,n)@np.linalg.inv(polys(nodes(n),n)))/(b/g['r'][:,0])
    angular=polys(x[0],2*l)[:,::2]@np.linalg.inv(polys(g['x'].ravel(),2*l)[:,::2])
    e,f,v,dw=[radial@g[k]@angular.T for k in ('e','f','v','omega')]
    w=1-x*x; S=r*r+a*a*x*x; D=r*r-2*r+a*a
    X=w*(r*r+a*a+2*r*a*a*w/S); W=2*r*a*w/(S*X)
    g0=np.zeros((4,4,len(z),len(z)),complex)
    h=np.zeros_like(g0)
    g0[0,0]=-1+2*r/S; g0[0,3]=g0[3,0]=-W*X
    g0[1,1]=S/D; g0[2,2]=S/w; g0[3,3]=X
    h[0,0]=-D*w/X*(2*e-f)+X*W*(2*dw+W*f)
    h[0,3]=h[3,0]=-X*(dw+W*f)
    h[1,1]=2*v*S/D; h[2,2]=2*v*S/w; h[3,3]=X*f
    def jet(F):
        def der(i,j):
            val=np.mean(F*z[:,None]**(-i)*z[None,:]**(-j),axis=(2,3))
            return math.factorial(i)*math.factorial(j)*val.real/(dr**i*dx**j)
        first=np.zeros((4,4,4)); second=np.zeros((4,4,4,4))
        first[1]=der(1,0); first[2]=der(0,1)
        second[1,1]=der(2,0); second[2,2]=der(0,2)
        second[1,2]=second[2,1]=der(1,1)
        return der(0,0),first,second
    return jet(g0),jet(h)

I=range(4)
epsilon=np.zeros((4,)*4)
for p in itertools.permutations(I):
    epsilon[p]=np.linalg.det(np.eye(4)[list(p)])

def geometry(g,f,F):
    gi=np.linalg.inv(g)
    C=(f.transpose(1,0,2)+f.transpose(1,2,0)-f)/2
    R=np.empty((4,)*4,dtype=g.dtype)
    for i,j,k,l in itertools.product(I,repeat=4):
        R[i,j,k,l]=(F[k,j,i,l]+F[l,i,j,k]-F[k,i,j,l]-F[l,j,i,k])/2
    contract=np.einsum('mn,mil,njk->ijkl',gi,C,C)
    R+=contract-contract.swapaxes(2,3)
    Ric=np.einsum('ik,ijkl->jl',gi,R)
    return Ric,R,gi,np.einsum('ij,jkl->ikl',gi,C)

def residual(g,r,x):
    """Direct Riemann and dual-Riemann contractions without a Carter frame."""
    base,pert=jets(g,r,x)
    R0,R,gi,C=geometry(*base)
    assert np.max(abs(R0))<1e-8, R0
    dRic=geometry(*(v+1e-24j*h for v,h in zip(base,pert)))[0].imag/1e-24
    a=g['a']; S=r*r+a*a*x*x
    dual=S/2*np.einsum('ijpq,pk,ql,klmn->ijmn',epsilon,gi,gi,R)
    z=scalar(a,np.asarray(r),np.asarray(x),order=112)
    if g['sector']=='GB': z=z.real
    if g['sector']=='CS': z=1j*z.imag
    Z,Zr,Zx,Zrr,Zxx,Zrx=z
    dZ=np.array([0,Zr,Zx,0])
    H=-np.einsum('ijk,i->jk',C,dZ)
    H[1,1]+=Zrr; H[2,2]+=Zxx; H[1,2]+=Zrx; H[2,1]+=Zrx
    h=gi@H@gi
    src=2*np.outer(dZ,dZ.conjugate()).real+np.einsum('ikjl,kl->ij',R+1j*dual,h).real
    return np.max(abs(dRic-src))

def thermal(a,sector):
    """Independent benchmark from the two energy formulae."""
    with mp.workdps(55):
        if a==0:
            return np.array([73/30720,0.,73*mp.pi/1920,73/7680],float)*(sector!='CS')
        def energy(s):
            t=mp.acos(s); q=mp.sin(t); L=mp.log(s/mp.cos(t/2))
            I=mp.clsin(2,mp.pi-2*t)/2-mp.clsin(2,mp.pi-t)
            R=4*s**8-4*s**7-12*s**6+13*s**5+13*s**4-18*s**3-s**2+4*s+4
            P=1080*s**5-1620*s**4-3228*s**3+848*s**2+1501*s-9
            E=(R/(64*(1+s)*q**8)-t*s*(s-1)**2*(s+3)/(32*(1+s)*q**9)+
               s*(5-2*s**2)*L/(32*q**10)-3*I/(32*q**11))
            D=(P/(6720*(1+s)*q**4)+(16*s**4-12*s**2+1)*t/(40*q**5)+
               (16*s**5-20*s**3+5*s)*L/(20*q**6))
            return {'GB':(E+D)/2,'CS':(E-D)/2,'both':E}[sector]
        q=mp.mpf(a); s=mp.sqrt(1-q*q); b=1+s
        V=energy(s); dV=mp.diff(energy,s)
        return np.array([((1-s+s*s)*V/(s*b)-(1-s)*dV)/4,
                         q*(dV-(1-s)*V/(s*b))/4,mp.pi*b*V/s,V/2],float)

def run():
    rows=[]
    for a,nl,sectors in [(0,[14],['GB']),(.5,[20],['GB','CS']),(.8,[28,36],['GB','CS']),
                         (.9,[16,24,32,40],['GB','CS','both']),(.99,[36,48],['both'])]:
        b=1+np.sqrt(1-a*a); s=b-1
        K=np.array([[-s/(2*b)+a*a/(s*b*b),-a/(2*s*b*b)],
                    [-a/(2*b)-a/(s*b),1/(2*s*b)]])
        for n in nl:
            for sector in sectors:
                g=solve_metric(a,n,n//2,sector,order=100)
                m,j=np.linalg.solve(K,-np.array([g['kappa'],g['Omega']]))
                vals=np.array([g['kappa'],g['Omega'],g['entropy'],m])
                diff=abs(vals-thermal(a,sector))
                err=max(residual(g,b+y,x) for y,x in ((.22,.33),(.52,-.72),(1.2,.19),(2.7,.45)))
                row={k:v for k,v in g.items() if np.ndim(v)==0}
                row.update(dM_potentials=m,dJ_potentials=j,off_grid_Ricci=err,
                           kappa_difference=diff[0],Omega_difference=diff[1],
                           entropy_difference=diff[2],dM_difference=diff[3])
                rows.append(row)
                print('%4.2f %2d %4s Ricci %.2e Wald*64 %.12g DeltaS*64 %.2e k/O %.2e %.2e'%
                      (a,n,sector,err,64*g['entropy'],64*diff[2],diff[0],diff[1]),flush=True)
                if n==nl[-1]:
                    assert err<3e-7 and diff.max()<2e-8
                    assert g['constraint_err']<1e-6 and g['axis_err']<1e-7
    g=solve_metric(.9,32,16)
    old,h=metric_at(g,2.,1/3)
    print('Fixed M,J at q=.9, r=2, x=1/3 in (t,u,theta,phi)\n',h)
    with (Path(__file__).resolve().parents[1]/'results'/'metric_audit.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)

if __name__=='__main__':
    run()
