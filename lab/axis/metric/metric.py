"""Stationary neutral correction in axial variables, m=1.
Test solver by interior Chebyshev collocation. All returned perturbations
multiply (alpha'/m^2)^2. The seed has fixed strip scale s and fixed J.
"""
import numpy as np
from scipy.linalg import solve
from numpy.polynomial import chebyshev as cheb

def nodes(n):
    return np.cos(np.pi*(np.arange(n)+0.5)/n)
def polys(x,n,d=0):
    return cheb.chebvander(x,n-1-d) @ cheb.chebder(np.eye(n),d)
def matrices(n):
    x=nodes(n)
    v=polys(x,n); inv=np.linalg.inv(v)
    def integral(y):
        return polys(y,n+1) @ cheb.chebint(np.eye(n),lbnd=-1) @ inv/2
    return (x+1)/2,polys(x,n,1)@inv*2,polys(x,n,2)@inv*4,integral(x),integral(np.array([1.]))[0],polys(np.array([1.,-1]),n)@inv
def angles(n):
    x=nodes(2*n)[:n]
    def der(k,p):
        return polys(x,2*n,k)[:,p::2] @ np.linalg.inv(polys(x,2*n)[:,p::2])
    return x,der(1,0),der(2,0),der(1,1),der(2,1)

def scalar(a,r,x,order=76):
    # Differentiate the Li--Hu--Yunes generator before evaluation.
    # H=(1+s+u(2t-1))*y+(2s+(1-s+u)t)*(1+s+u*((1+x)t-1))
    # m replaces 1 in each of the three affine factors, keeping y,s fixed.
    # return Z by Taylor jets with respect to r,x via symbolic differentiation.
    global _generator
    if '_generator' not in globals():
        import sympy as sp
        Y,X,S,M,U,T=sp.symbols('y x s m u t')
        H=(M+S+U*(2*T-1))*Y+(2*S+(M-S+U)*T)*(M+S+U*((1+X)*T-1))
        D=sp.diff(1/H,M,2)
        Z=-(D/2+U*sp.diff(D,U)/4).subs(M,1)
        _generator=sp.lambdify([Y,X,S,U,T],[Z,Z.diff(Y),Z.diff(X),Z.diff(Y,2),Z.diff(X,2),Z.diff(X,Y)],'numpy',cse=True)
    s=np.sqrt(1-a*a)
    t,w=np.polynomial.legendre.leggauss(order)
    values=_generator((r-1-s)[...,None],x[...,None],s,1j*a,(t+1)/2)
    return np.array([np.sum(v*w/2,axis=-1) for v in values])

def source(a,r,x,sector='both',order=76):
    """Trace-reversed source in the positively oriented Carter coframe.
    Return tr_K, R_phi_phi/X, R^t_phi, tr_base, R_11-R_22, R_12.
    """
    s=np.sqrt(1-a*a); d=(r-1-s)*(r-1+s); w=1-x*x; L=np.sqrt(d*w)
    z=scalar(a,r,x,order)
    if sector=='GB': z=z.real
    if sector=='CS': z=1j*z.imag
    Z,R,T,RR,TT,RT=z
    S=r*r+a*a*x*x; H=r*r+a*a; N=H*H-a*a*d*w
    k=(r+1j*a*x)**-3
    # E=Re k and B=-Im k for C.  For -dual(C) these become Im k and Re k.
    E=lambda z: (np.conj(k)*z).real
    B=lambda z: (np.conj(k)*z).imag
    g0=(-(r-1-r*d/S)*R-a*a*w*x*T/S)/S
    g3=(r*d*R/S-(x+a*a*w*x/S)*T)/S
    g1=d*RR/S-g0; g2=w*TT/S+g3
    g03=a*L*(r*R-x*T)/S**2; g12=L*(RT-(a*a*x*R+r*T)/S)/S
    y0=E(-2*g1+g2+g3); y3=E(g0-g1+2*g2)
    y03=3*B(g12)+E(g03)
    y1=E(-2*g0-g2-g3)+2*d*abs(R)**2/S
    y2=E(g0-g1+2*g3)+2*w*abs(T)**2/S
    y12=-3*B(g03)+E(g12)+2*L*(R*T.conj()).real/S
    return (y3-y0,(a*a*d*w*y0+H**2*y3-2*a*H*L*y03)/N,
            (H*a*w*(y0+y3)-(H*H+a*a*d*w)*w*y03/L)/S,y1+y2,y1-y2,y12)

def solve_metric(a,n=24,l=10,sector='both',order=76):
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
    Ar=Nr/N-2*r/S; Ax=Nx/N-2*a*a*x/S-2*x/w
    Br=-4*a**3*w*r*x/(S*N); Bx=-2*a*(N-r*Nr)/(N*S)
    B2=d*Br**2+w*Bx**2; A2=d*Ar**2+w*Ax**2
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
    # Basis functions t*p(t); odd twist can also be taken as t*p(t).
    shape=(n,l)
    dr=-t**2/b*(t*dt+np.eye(n))/t.T
    drr=(t**4/b**2*(t*dtt+2*dt)+2*t**3/b**2*(t*dt+np.eye(n)))/t.T
    Dr=np.kron(dr,np.eye(l)); Drr=np.kron(drr,np.eye(l))
    e=solve(L(3),flat(-S*trK)).reshape(shape)
    er=dr@e; ex=e@dx.T
    # Solve the self-adjoint Jacobi system with source-corrected twist.
    Q=L(2)-2*mat(B2)
    R=2*(col(d*Br)*Dr+col(w*Bx)*Ox+mat(d*Ar*Br+w*Ax*Bx))
    P=-2*(col(d*Br)*Dr+col(w*Bx)*Dx)
    T=L(2,True)-mat(A2+B2)
    s1=-2*S*phi-d*er*Ar-w*ex*Ax-2*w*Bx*ax
    s2=-d*er*Br-w*ex*Bx-w*(ax@dx.T)+(2*x+w*Ax)*ax
    sol=solve(np.block([[Q,R],[P,T]]),np.r_[flat(s1),flat(s2)])
    f,h=sol.reshape(2,n,l)
    fr=dr@f; fx=f@dx.T
    cr=dr@h+Ar*h; cx=h@ox.T+Ax*h+ax
    wr=-w/X*(cx+(e-2*f)*Bx)
    wx=d/X*(cr+(e-2*f)*Br)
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
    Z=scalar(a,np.asarray(b),x.ravel(),order)[0]
    K=(b+1j*a*x.ravel())**-3
    density=(sector!='CS')*Z.real*K.real+(sector!='GB')*Z.imag*K.imag
    area=np.pi*b*(sphere@theta_h-4*dm/s)
    wald=-2*np.pi*b*(sphere@density)
    axis=polys(np.array([1.]),2*l)[:,::2]@np.linalg.inv(polys(x.ravel(),2*l)[:,::2])
    return dict(a=a,sector=sector,n=n,l=l,mass=dm,spread_M=np.ptp(mass),k=np.mean(k),
                o=np.mean(o),kappa=np.mean(kappa),Omega=np.mean(Omega),
                spread_k=np.ptp(k),spread_o=np.ptp(o),axis_err=abs((v-f/2)@axis.T).max(),
                curl_err=abs(omega@dx.T-wx).max(),constraint_err=abs(constraints).max(),
                area=area,wald=wald,entropy=area+wald,r=r,x=x,e=e,f=f,v=v,omega=omega,h=h)

def interpolate(g,r,x,dr=0,dx=0):
    """Spectral interpolant and derivatives of (e,f,v,delta omega)
    for the strip seed at one point, in the coordinates (r,x).
    The horizon is included. x may be negative.
    """
    n,l,a=g['n'],g['l'],g['a']
    b=1+np.sqrt(1-a*a); t=b/r
    if not (0<t<=1+1e-14 and abs(x)<=1 and dr in (0,1,2) and dx in (0,1,2)):
        raise ValueError('Need a subextremal exterior point and 0,1,2 derivatives')
    tx=np.array([2*t-1]); ax=np.array([x])
    T=polys(tx,n); Tp=2*polys(tx,n,1); Tpp=4*polys(tx,n,2)
    row=[t*T, -t/r*(T+t*Tp), t/r**2*(2*T+4*t*Tp+t*t*Tpp)][dr]
    R=np.linalg.solve(polys(nodes(n),n).T,row.T).ravel()/(b/g['r'][:,0])
    L=np.linalg.solve(polys(g['x'].ravel(),2*l)[:,::2].T,polys(ax,2*l,dx)[:,::2].T).ravel()
    return np.array([R@g[field]@L for field in ('e','f','v','omega')])

def kerr_data(m,j,u,x):
    a=j/m
    s=np.sqrt(m*m-a*a)
    r=m+s*np.cosh(u)
    d=(s*np.sinh(u))**2; w=1-x*x
    S=r*r+a*a*x*x; N=(r*r+a*a)**2-a*a*d*w
    return np.array([s*np.sinh(u)*np.sqrt(w),w*N/S,S,2*m*a*r/N])

def metric_at(g,r,x,fixed='MJ'):
    """Return (background,correction) covariant matrices in (t,u,theta,phi).
    Inputs use the background r=1+s*cosh(u), x=cos(theta). The horizon and
    axis are coordinate-degenerate. The Kerr completion is at fixed u,theta.
    fixed='MJ' holds ADM charges, 'seed' holds the strip scale and J.
    """
    a=g['a']; u=np.arccosh(max(1.,(r-1)/np.sqrt(1-a*a)))
    e,f,v,dw=interpolate(g,r,x)
    rho,X,S,o=kerr_data(1.,a,u,x)
    def full(m,j):
        rho,X,S,o=kerr_data(m,j,u,x)
        # rho^2/X = Delta*Sigma/N, continuous up to the axis.
        s=np.sqrt(m*m-(j/m)**2)
        r=m+s*np.cosh(u); d=(s*np.sinh(u))**2
        lapse=d*S/((r*r+(j/m)**2)**2-(j/m)**2*d*(1-x*x))
        return np.array([[-lapse+X*o**2,0,0,-X*o],[0,S,0,0],[0,0,S,0],[-X*o,0,0,X]])
    old=full(1.,a); lapse=X*o**2-old[0,0]
    hh=np.diag([-(2*e-f)*lapse+X*o*(f*o+2*dw),2*S*v,2*S*v,X*f])
    hh[0,3]=hh[3,0]=-X*(dw+f*o)
    if fixed=='MJ':
        hh-=g['mass']*full(1.+1e-24j,a).imag/1e-24
    elif fixed!='seed':
        raise ValueError('fixed must be MJ or seed')
    return old,hh

if __name__=='__main__':
    sample=solve_metric(.9,28,14)
    print({k:v for k,v in sample.items() if np.ndim(v)==0})
    print('Kerr and fixed-charge coefficient at r=2, x=1/3, basis (t,u,theta,phi)')
    for arr in metric_at(sample,2.,1/3):
        print(arr)
