"""Axially factored Chebyshev collocation, m=1.
The original solver in metric.py is kept unchanged. This copy of its
solve_metric routine uses h_tw = w * z with odd z. All formulas with
explicit 1/w poles in the twist equation have been cancelled analytically.
"""
import numpy as np
from scipy.linalg import solve
from metric import matrices, angles, polys, source
import metric as m
from fields import hps_jets

def solve_regular(a,n,l,sector,order,balanced=True):
    saved=m.scalar
    try:
        if order==0:
            m.scalar=hps_jets
        return solve_metric(a,n,l,sector,order,balanced)
    finally:
        m.scalar=saved

def solve_metric(a,n=24,l=10,sector='both',order=76,balanced=True):
    """Solve at Gauss nodes t=r+/r and x=cos(theta)>0, fixed J and s.
    l = number of independent nodes per hemisphere.
    """
    s=np.sqrt(1-a*a); b=1+s
    t,dt,dtt,integ,integ1,end=matrices(n)
    x,dx,dxx,ox,oxx=angles(l)
    t=t[:,None]; x=x[None,:]
    r=b/t; d=(r-1-s)*(r-1+s); w=1-x*x
    S=r*r+a*a*x*x; H=r*r+a*a; N=H*H-a*a*d*w; X=w*N/S
    Nr=4*r*H-2*a*a*(r-1)*w; Nx=2*a*a*x*d
    Ar=Nr/N-2*r/S; C=Nx/N-2*a*a*x/S; Ax=C-2*x/w
    br=-4*a**3*r*x/(S*N); Br=w*br; Bx=-2*a*(N-r*Nr)/(N*S)
    B2=d*Br**2+w*Bx**2
    trK,phi,torque,trB,anis,off=source(a,r,x,sector,order)
    al=-2*integ@(S*torque*b/t**2)
    ax=al/X
    Dx=np.kron(np.eye(n),dx); Dxx=np.kron(np.eye(n),dxx)
    Ox=np.kron(np.eye(n),ox); Oxx=np.kron(np.eye(n),oxx)
    def flat(v): return np.broadcast_to(v,(n,l)).reshape(-1)
    def col(v): return flat(v)[:,None]
    def mat(v): return np.diag(flat(v))
    def L(k,odd=False):
        return (col(d)*Drr+col(k*(r-1))*Dr+
                col(w)*(Oxx if odd else Dxx)-col(k*x)*(Ox if odd else Dx))
    # Interpolate radial fields with zero value at infinity by including
    # the extra t=0 node in every radial differential operator.
    # Basis functions t*p(t); the odd amplitude z also has this form.
    shape=(n,l)
    dr=-t**2/b*(t*dt+np.eye(n))/t.T
    drr=(t**4/b**2*(t*dtt+2*dt)+2*t**3/b**2*(t*dt+np.eye(n)))/t.T
    Dr=np.kron(dr,np.eye(l)); Drr=np.kron(drr,np.eye(l))
    e=solve(L(3),flat(-S*trK)).reshape(shape)
    er=dr@e; ex=e@dx.T
    # Solve the self-adjoint Jacobi system with source-corrected twist.
    Q=L(2)-2*mat(B2)
    # D_x(w z) + A_x w z = w z_x + (w C - 4 x) z.
    # L2(w z)/w - (A^2 + B^2)z has no axial pole. In particular
    # the radial drift stays 2(r-1), while angular drift becomes -6x.
    R=2*col(w)*(col(d*Br)*Dr+col(w*Bx)*Ox+
                mat(d*Ar*Br+(w*C-4*x)*Bx))
    P=-2*(col(d*br)*Dr+col(Bx)*Dx)
    T=L(2,True)-col(4*x)*Ox+mat(-2-d*Ar**2-w*C**2+4*x*C-B2)
    s1=-2*S*phi-d*er*Ar-w*ex*Ax-2*w*Bx*ax
    s2=-d*er*br-ex*Bx-(ax@dx.T)+C*ax
    if balanced:
        # Diagonal change of units after cancellation: unknown w*z at
        # Gauss nodes, with the second equation multiplied by w. This
        # does not change the interpolation space or differentiation.
        W=col(w)
        sol=solve(np.block([[Q,R/W.T],[W*P,(W*T)/W.T]]),
                  np.r_[flat(s1),flat(w*s2)])
        f,h_nodal=sol.reshape(2,n,l)
        z=h_nodal/w
    else:
        sol=solve(np.block([[Q,R],[P,T]]),np.r_[flat(s1),flat(s2)])
        f,z=sol.reshape(2,n,l)
    h=w*z
    fr=dr@f; fx=f@dx.T
    cr_div=dr@z+Ar*z
    cr=w*cr_div; cx=w*(z@ox.T)+(w*C-4*x)*z+ax
    wr=-S/N*(cx+(e-2*f)*Bx)
    wx=d*S/N*(cr_div+(e-2*f)*br)
    omega=-integ@(wr*b/t**2)
    # Base factor by the trace. The omitted tracefree equations are
    # evaluated as a numerically independent consistency test below.
    g=(S*(trK-trB)+d*er*Ar+w*ex*Ax+(r-1-d*Ar)*fr+(-x-w*Ax)*fx+
       d*Br*cr+w*Bx*cx-B2*f)/2
    v=solve(L(1),flat(g)).reshape(shape)
    # E_uu-E_tt and E_ut in strip coordinates, t here means theta.
    # K_ij= -n_ij-n_i n_j+n_(i A_j)-A_i A_j/2+(*B)_i(*B)_j/2.
    # n=log rho and Ric^base_ij = -delta_ij Lap(v)+K_ij+connection*n.
    def strip(gr,gx): return np.array(np.broadcast_arrays(np.sqrt(d)*gr,-np.sqrt(w)*gx))
    def tf(c,g): return np.stack((c[0]*g[0]-c[1]*g[1],c[0]*g[1]+c[1]*g[0]))
    da=strip(Ar,Ax); db=strip(Br,Bx); dn=strip((r-1)/d,-x/w)
    de=strip(er,ex); df=strip(fr,fx); dc=strip(cr,cx)-db*f
    dv=strip(dr@v,v@dx.T); dv0=strip(r/S,a*a*x/S)
    he=np.stack((d*(drr@e)+(r-1)*er-w*(e@dxx.T)+x*ex,-2*np.sqrt(d*w)*(er@dx.T)))
    constraints=(-he+tf(de,da-2*dn+2*dv0)+tf(dn-da,df)-tf(db,dc)
                 +2*tf(dn,dv)-S*np.stack((anis,-2*off)))
    # Observables of the seed, then the Kerr completion at fixed M,J.
    mass=b/2*(end[1]@(f/t))
    k0=s/(2*b); o0=a/(2*b)
    k=k0*end[0]@(e-f/2-v)
    o=-integ1@(wr*b/t**2)
    dm=mass.mean()
    # subtract dm * d_M at fixed J
    kappa=k-dm*k0*(-1+2*a*a/(s*s*b))
    Omega=o+dm*o0*(3+2*a*a/(s*b))
    # Wald entropy by horizon integration and ADM completion. The
    # order-alpha' Euler constant is outside this coefficient.
    theta_h=end[0]@(f/2+v)
    mu=2/(1-(np.arange(l)*2)**2)
    sphere=mu@np.linalg.inv(polys(x.ravel(),2*l)[:,::2])
    Z=m.scalar(a,np.asarray(b),x.ravel(),order)[0]
    K=(b+1j*a*x.ravel())**-3
    density=(sector!='CS')*Z.real*K.real+(sector!='GB')*Z.imag*K.imag
    area=np.pi*b*(sphere@theta_h-4*dm/s)
    wald=-2*np.pi*b*(sphere@density)
    axis=polys(np.array([1.]),2*l)[:,::2]@np.linalg.inv(polys(x.ravel(),2*l)[:,::2])
    return dict(a=a,sector=sector,n=n,l=l,mass=dm,spread_M=np.ptp(mass),k=np.mean(k),
                o=np.mean(o),kappa=np.mean(kappa),Omega=np.mean(Omega),
                spread_k=np.ptp(k),spread_o=np.ptp(o),axis_err=abs((v-f/2)@axis.T).max(),
                curl_err=abs(omega@dx.T-wx).max(),constraint_err=abs(constraints).max(),
                area=area,wald=wald,entropy=area+wald,r=r,x=x,e=e,f=f,v=v,omega=omega,h=h,z=z)

