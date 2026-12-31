"""Independent four-dimensional tensor and asymptotic tests in a horizon-penetrating chart."""
import numpy as np
from numpy.polynomial import chebyshev as cheb
import csv
from functools import lru_cache
from fields import J, hps_jets
from independent import curvature,scalar_data
from check_metric import thermal,epsilon
from build_grid import jobs,load,data
import metric as m

points=[(.003,.9997),(.003,-.92),(.003,.13),(.017,-.99995),(.017,.47),
        (.073,-.37),(.121,.985),(.36,-.81),(.72,.07),(1.6,.59),(4.1,-.28),(9.7,.93)]

def coefficients(row):
    a=row['a'];b=1+np.sqrt(1-a*a);n,l=row['n'],row['l']
    V=np.linalg.inv(cheb.chebvander(2*b/row['r'][:,0]-1,n-1))
    W=np.linalg.inv(cheb.chebvander(row['x'].ravel(),2*l-1)[:,::2])
    return np.stack([V@(row[k]*row['r']/b)@W.T for k in ('e','f','v','omega')])

def basis(x,n,d=0):
    return cheb.chebvander(np.atleast_1d(x),n-1-d)@cheb.chebder(np.eye(n),d)
def fields(c,r,x,b):
    _,n,l=c.shape
    t=b/r
    P=[basis(2*t-1,n,i)[0]*2**i for i in range(3)]
    A=[t*P[0],-t/r*(P[0]+t*P[1]),t/r**2*(2*P[0]+4*t*P[1]+t**2*P[2])]
    B=[basis(x,2*l,i)[0,::2] for i in range(3)]
    values=np.array([A[i]@c@B[j] for i,j in [(0,0),(1,0),(0,1),(2,0),(0,2),(1,1)]])
    return [J(*z) for z in values.T]

def local_jets(row,c,r0,x0):
    a=row['a']; s=np.sqrt(1-a*a); b=1+s
    e,f,v,o=fields(c,r0,x0,b)
    # At first order: dt=dv-H(1+p eps)dr/Delta, dphi=dpsi-[a(1+p eps)+eps H oH]dr/Delta.
    # No boundary conditions are fitted at the sample latitude.
    p=-row['k']*2*b/s; oH=row['o']
    r,x=J(r0,1),J(x0,0,1)
    D=(r-b)*(r-1+s); w=1-x*x; S=r*r+a*a*x*x; H=r*r+a*a
    N=H*H-a*a*D*w; X=w*N/S; W=2*a*r/N
    C=-a*S/N
    c1=p*C+H*(o-oH)/D
    eps=1j*1e-22
    entries={
        (0,0):-1+2*r/S+eps*(-D*S/N*(2*e-f)+X*W*(W*f+2*o)),
        (0,1):1+eps*(S*H/N*(2*e-f+p)-X*((W*f+o)*C+W*c1)),
        (0,3):-X*(W+eps*(o+W*f)),
        (1,1):eps*(2*S*(v-e+f/2-p)/D-S*a*a*w/N*(2*e-f+2*p)+X*(C*C*f+2*C*c1)),
        (1,3):-a*w+eps*X*(f*C+c1),
        (2,2):S/w*(1+eps*2*v),
        (3,3):X*(1+eps*f)}
    g=np.zeros((4,4),complex); d=np.zeros((4,4,4),complex); dd=np.zeros((4,4,4,4),complex)
    for (i,j),val in entries.items():
        z,zr,zx,zrr,zxx,zrx=val.v
        g[i,j]=g[j,i]=z
        d[1:3,i,j]=d[1:3,j,i]=[zr,zx]
        dd[1:3,1:3,i,j]=dd[1:3,1:3,j,i]=[[zrr,zrx],[zrx,zxx]]
    return g,d,dd

@lru_cache(None)
def jets(a,r,x,sector):
    return scalar_data(a,r,x,sector)

def select(z,ch):
    return z.real if ch=='GB' else 1j*z.imag if ch=='CS' else z

def src(inv,R,K,dual,Z):
    z,u,v,uu,vv,uv=Z
    grad=np.array([0,u,v,0]); h=-np.einsum('kij,k->ij',K,grad)
    h[1:3,1:3]+=np.array([[uu,uv],[uv,vv]])
    return (2*np.outer(grad,grad.conj())+np.einsum('icjd,cd->ij',R+1j*dual,inv@h@inv)).real

def tensor(row,c,point,zquad):
    y,x=point
    a=row['a']; b=1+np.sqrt(1-a*a); r=b+y
    S=r*r+a*a*x*x; w=1-x*x
    at=local_jets(row,c,r,x)
    inv,K,R,ric=curvature(*at)
    lhs=ric.imag/1e-22
    inv,K,R=inv.real,K.real,R.real
    dual=S*np.einsum('ijmn,mu,nv,uvkl->ijkl',epsilon,inv,inv,R,optimize=True)/2
    scale=np.array([1.,1.,np.sqrt(w),1/np.sqrt(w)])
    def norm(arr):return abs(arr*np.outer(scale,scale)).max()
    # HPS derivatives via differentiation at 48 decimal digits, external to the solver.
    zH=jets(a,r,x,row['sector'])
    rhs=src(inv,R,K,dual,zH)
    rhsQ=src(inv,R,K,dual,select(zquad,row['sector']))
    # k=-partial_r in ingoing Kerr. Curvature source is evaluated on the background.
    direct=2*abs(zH[1])**2-2*(zH[3]/(r-1j*a*x)**3).real
    return dict(y=y,x=x,vacuum=norm(ric.real),source=norm(rhs),
                ricci_H=norm(lhs-rhs),ricci_Q=norm(lhs-rhsQ),
                src_gap=norm(rhs-rhsQ),null_identity=abs(direct-rhs[1,1]),
                null_error=abs(direct-lhs[1,1]),normalized=norm(lhs-rhs)/(1+norm(rhs)))

def observables(row,c):
    a=row['a']; s=np.sqrt(1-a*a); b=1+s; _,n,l=c.shape
    ch=row['sector']
    x,w=np.polynomial.legendre.leggauss(73)
    Y=basis(x,2*l)[:,::2].T
    # ADM coefficients from g_tt, spatial falloff, and current dipole in g_tphi.
    e0,f0,v0,o0=(basis(-1,n)[0]@c)@Y
    o1=2*basis(-1,n,1)[0]@c[3]@Y
    o2=2*basis(-1,n,2)[0]@c[3]@Y
    M=b*(f0-2*e0)/2; Jcoef=(b**3*o2+a*a*b*o0)/2
    mu=w@M/2
    e,f,v,o=(basis(1,n)[0]@c)@Y
    k=s/(2*b)*(e-f/2-v)
    # Fixed angular momentum mass subtraction. Area from induced horizon metric.
    kappa=w@k/2-mu*s/(2*b)*(-1+2*a*a/(s*s*b))
    Omega=w@o/2+mu*a/(2*b)*(3+2*a*a/(s*b))
    area_seed=np.pi*b*(w@(v+f/2))
    area=area_seed-4*np.pi*b*mu/s
    z=select(hps_jets(a,b,x)[0],ch)
    Wald=-2*np.pi*b*w@((z.conj()/(b+1j*a*x)**3).real)
    Kref,Oref,Sref,Mref=thermal(a,ch)
    jac=np.array([[-s/(2*b)+a*a/(s*b*b),-a/(2*s*b*b)],
                  [-a/(2*b)-a/(s*b),1/(2*s*b)]])
    mpot,jpot=np.linalg.solve(jac,-np.array([kappa,Omega]))
    # J2 at fixed potentials is -dG2/dOmega. By homogeneity 2 M2=E at m=1.
    # Instead use linearized first law / Kerr Jacobian applied to closed K2,Omega2.
    Jref=np.linalg.solve(jac,-np.array([Kref,Oref]))[1]
    return dict(mu=mu,deltaJ_max=abs(Jcoef).max(),M_asymptotic_gap=max(abs(M-b*v0).max(),abs(M-mu).max(),abs(M-row['mass']).max()),
         angular_leakage=max(abs(o0).max(),abs(o1).max()),kappa=kappa,Omega=Omega,
         k_spread=np.ptp(k),o_spread=np.ptp(o),area_quarter=area,area_seed_quarter=area_seed,
         Wald=Wald,entropy=area+Wald,M_pot=mpot,J_pot=jpot,M_pot_gap=abs(mpot-Mref),J_pot_gap=abs(jpot-Jref),
         M_ham_gap=abs(mu+Mref/2-s/(4*np.pi*b)*(area_seed+Wald)),kappa_gap=abs(kappa-Kref),
         Omega_gap=abs(Omega-Oref),entropy_gap=abs(area+Wald-Sref),Wald_gap=abs(Wald-row['wald']),
         area_gap=abs(area-row['area']),axis=row['axis_err'],constraint=row['constraint_err'],curl=row['curl_err'])
def write(name,rows):
    with (data/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)

def run():
    rows=[];full=[]
    for j in dict.fromkeys(jobs()):
        a,n,l,sector,order=j
        meta=dict(q=a,n=n,l=l,sector=sector,order=order)
        row=load(j); c=coefficients(row)
        obs=observables(row,c)
        r=np.array([1+np.sqrt(1-a*a)+y for y,x in points]); x=np.array([x for y,x in points])
        zs=m.scalar(a,r,x,160).T
        grid=[tensor(row,c,p,z) for p,z in zip(points,zs)]
        full.extend([{**meta,**p} for p in grid])
        worst={key:max(p[key] for p in grid) for key in list(grid[0])[2:]}
        print(*j,'max',worst['ricci_H'],obs['entropy_gap'],obs['deltaJ_max'],flush=True)
        rows.append(dict(**meta,**obs,**worst))
    write('mesh.csv',rows)
    write('points.csv',full)
if __name__=='__main__':run()
