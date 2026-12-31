"""Independent mixed metric calculation in a strip, auxiliary to the area test.
Dimensionless pure coupling squares as in arXiv:2611.04945. The seed fixes
strip scale and J, then a bivariate mass substitution holds ADM charges fixed.
"""
from horizon import *
import regular, fields
from fields import J
import itertools, time
from scipy.linalg import solve
# index order 0=t,1=r,2=x,3=phi. All tensors carry the grid as last index.
def C(expr,*a):
    u,v=expr.split('->')
    return np.einsum(','.join(t+'z' for t in u.split(','))+'->'+v+'z',*a,optimize=False)
def ci(g):
    a=np.zeros_like(g)
    d=g[0,0]*g[3,3]-g[0,3]**2
    a[0,0]=g[3,3]/d; a[3,3]=g[0,0]/d; a[0,3]=a[3,0]=-g[0,3]/d
    a[1,1]=1/g[1,1]; a[2,2]=1/g[2,2]
    return a
def mm(*gs):
    v=gs[0]
    for g in gs[1:]:v=C('ij,jk->ik',v,g)
    return v
def sym(g):return (g+g.swapaxes(0,1))/2
def lower(g):
    # Christoffels of the first kind, linear part of the covariant curvature.
    _,f,F=g
    conn=(f.transpose(1,0,2,3)+f.transpose(1,2,0,3)-f)*.5
    R=(F.transpose(2,1,0,3,4)+F.transpose(1,2,3,0,4)-F.transpose(1,2,0,3,4)-F.transpose(2,1,3,0,4))*.5
    return conn,R
def curve(a,b):
    # a^m_il b_mjk
    v=C('mil,mjk->ijkl',a,b)
    return v-v.swapaxes(2,3)
def geometry(g):
    conn,R=lower(g)
    I=ci(g[0]); G=C('ij,jkl->ikl',I,conn)
    R+=curve(G,conn)
    Ric=C('ik,ijkl->jl',I,R)
    return Ric,R,I,G
def mixRic(gs):
    a,b,c,d=gs
    I=ci(a[0])
    IB=-mm(I,b[0],I); IC=-mm(I,c[0],I)
    ID=-mm(I,d[0],I)-mm(IB,c[0],I)-mm(IC,b[0],I)
    A,B,E,D=[lower(y) for y in gs]
    g=lambda i,o:C("ij,jkl->ikl",i,o[0])
    ga=g(I,A);gb=g(IB,A)+g(I,B);gc=g(IC,A)+g(I,E)
    gd=g(ID,A)+g(I,D)+g(IB,E)+g(IC,B)
    R0=A[1]+curve(ga,A[0])
    RB=B[1]+curve(gb,A[0])+curve(ga,B[0])
    RC=E[1]+curve(gc,A[0])+curve(ga,E[0])
    RD=D[1]+curve(gd,A[0])+curve(ga,D[0])+curve(gb,E[0])+curve(gc,B[0])
    return sum(C('ik,ijkl->jl',i,k) for i,k in ((I,RD),(IB,RC),(IC,RB),(ID,R0)))
eps=np.zeros([4]*4)
for p in itertools.permutations(range(4)):eps[p]=round(np.linalg.det(np.eye(4)[list(p)]))
def dual(R,I,V):
    Z=C('bk,akmn->abmn',I,R)
    Z=C('aj,jbmn->abmn',I,Z)
    return np.einsum('ijab,abmnz->ijmnz',eps,Z)*(V*.5)
def raised(R,I):
    for t in ['ia,abcd->ibcd','jb,ibcd->ijcd','kc,ijcd->ijkd','ld,ijkd->ijkl']:
        R=C(t,I,R)
    return R
def volumes(g):
    return np.sqrt((g[0,3]**2-g[0,0]*g[3,3])*g[1,1]*g[2,2])
def scalarjet(v):
    _,r,x,rr,xx,rx=v
    du=np.zeros((4,r.size),v.dtype)
    ddu=np.zeros((4,4,r.size),v.dtype)
    du[1],du[2]=r,x
    ddu[1,1]=rr;ddu[2,2]=xx;ddu[1,2]=ddu[2,1]=rx
    return du,ddu
def trace(I,T):return C('ij,ij->',I,T)
def src(gjet,phi,mode):
    g=gjet[0]
    Ric,R,I,G=geometry(gjet)
    V=volumes(g)
    R1=dual(R,I,V)
    R2=dual(R1.transpose(2,3,0,1,4),I,V).transpose(2,3,0,1,4)
    K=C('ijkl,ijkl->',raised(R,I),-R2 if mode==0 else R1)
    du,ddu=scalarjet(phi)
    hess=ddu-C('ijk,i->jk',G,du)
    # S_GB = 4**R:H,  S_CS = -4*R:H plus derivative of Ricci
    h=mm(I,hess,I)
    Y=4*sym(C('ikjl,kl->ij',R2 if mode==0 else -R1,h))
    S=.5*C('i,j->ij',du,du)+Y-.5*g*trace(I,Y)
    return K+trace(I,hess),S
class Grid:
    def __init__(self,a,n,l):
        self.a=a;self.n=n;self.l=l
        self.s=np.sqrt(1-a*a); b=1+self.s
        t,dt,dtt,_,_,end=m.matrices(n)
        x,dx,dxx,ox,oxx=m.angles(l)
        t=t[:,None]; x=x[None,:]
        self.end=end;self.t=t
        self.dr=-t**2/b*(t*dt+np.eye(n))/t.T
        self.drr=(t**4/b**2*(t*dtt+2*dt)+2*t**3/b**2*(t*dt+np.eye(n)))/t.T
        self.dx=dx; self.dxx=dxx;self.ox=ox;self.oxx=oxx
        self.r,self.x=np.broadcast_arrays(b/t,x)
        self.d=(self.r-1-self.s)*(self.r-1+self.s)
        self.w=1-self.x**2
        self.S=self.r**2+a*a*self.x**2
    def jet(self,F,odd=False):
        D,E=(self.ox,self.oxx) if odd else (self.dx,self.dxx)
        return J(F,self.dr@F,F@D.T,self.drr@F,F@E.T,self.dr@F@D.T)
    def wave(self,R,odd=False):
        D,E=(self.ox,self.oxx) if odd else (self.dx,self.dxx)
        L=np.kron(np.eye(self.n),E-self.x[0,:,None]**2*E-2*self.x[0,:,None]*D)
        L+=np.kron((self.d[:,:1]*self.drr+2*(self.r[:,:1]-1)*self.dr),np.eye(self.l))
        y=solve(L,-self.S.ravel()*R).reshape(self.S.shape)
        return np.array([a.ravel() for a in self.jet(y,odd).v])
    def metric(self,U,V):
        n,l,a=self.n,self.l,self.a
        r=J(self.r,1);x=J(self.x,0,1);S=r*r+a*a*x*x;w=1-x*x;D=(r-1-self.s)*(r-1+self.s)
        N=(r*r+a*a)**2-a*a*D*w; X=w*N/S; O=2*r*a/N; F=D*S/N
        def pack(tt,tp,pp,z):
            arr=np.zeros((6,4,4,n*l))
            for i,j,H in [(0,0,tt),(0,3,tp),(3,3,pp),(1,1,S*z/D),(2,2,S*z/w)]:
                arr[:,i,j]=arr[:,j,i]=np.stack([np.broadcast_to(v,(n,l)).ravel() for v in H.v])
            g,d1,d2,d11,d22,d12=arr
            grd=np.zeros((4,4,4,n*l)); grd[1]=d1;grd[2]=d2
            hes=np.zeros((4,4,4,4,n*l)); hes[1,1]=d11;hes[2,2]=d22;hes[1,2]=hes[2,1]=d12
            return g,grd,hes
        a0=pack(-F+X*O*O,-X*O,X,1)
        def first(data):
            e,f,v,o=[self.jet(64*data[k]) for k in ('e','f','v','omega')]
            return pack(-F*(2*e-f)+X*O*(O*f+2*o),-X*(o+O*f),X*f,2*v),e,f,o
        g1,e,f,o=first(U)
        g2,E,B,P=first(V)
        # rho=rho0*(1+e), X=X0*(1+f), base=base0*(1+2v)
        gc=pack(-F*2*(e-f)*(E-B)+2*X*(o*P+O*(o*B+P*f)),-X*(o*B+P*f),X*0,0)
        return a0,g1,g2,gc

    def convert(self,T,g):
        I=ci(g); Y=mm(I,T)
        W=self.S.shape
        K=Y[0,0]+Y[3,3]
        return tuple(v.reshape(W) for v in (K,T[3,3]/g[3,3],Y[0,3],Y[1,1]+Y[2,2],Y[1,1]-Y[2,2],T[1,2]*np.sqrt(I[1,1]*I[2,2])))
    def cotton(self,T,bkg,phi):
        G=geometry(bkg)[3]
        R=np.zeros((4,4,4,T.shape[-1]))
        for i,j in itertools.product(range(4),repeat=2):
            if np.all(T[i,j]==0):continue
            u=T[i,j].reshape(self.S.shape)
            odd=(i+j==3 and i in (1,2))
            if i==j==1:
                R[1,i,j]=((self.dr@(self.d*u)-2*(self.r-1)*u)/self.d).ravel()
            else:R[1,i,j]=(self.dr@u).ravel()
            if i==j==2:R[2,i,j]=(((u*self.w)@self.dx.T+2*self.x*u)/self.w).ravel()
            else:R[2,i,j]=(u@(self.ox if odd else self.dx).T).ravel()
        aux=C('kaj,ik->aij',G,T)
        R-=aux+aux.swapaxes(1,2)
        du=scalarjet(phi)[0]
        g=bkg[0]
        # epsilon^sdal g_lm grad_s theta nabla_a R_nd
        A=-np.einsum('sdal,sz,anzd->lnz',eps,du,R.swapaxes(2,3))/volumes(g)
        return 4*sym(mm(g,A))
def setup(a,n,l,check=True):
    grid=Grid(a,n,l)
    U,V=[solve_regular(a,n,l,c,0) for c in ('GB','CS')]
    gs=grid.metric(U,V)
    opt=gs[0]
    phi=fields.hps_jets(a,grid.r,grid.x).reshape(6,-1)
    S=mixRic(gs)
    csrc=None;sp=[]
    for i,channel in enumerate(('GB','CS')):
        P=16*(phi.imag if i else -phi.real)
        p0,t0=src(opt,P,i)
        ric=geometry(tuple(y+1j*1e-20*h for y,h in zip(opt,gs[1+i])))[0].imag*1e20
        if check:
            err=grid.convert(ric-t0,opt[0])
            mask=np.s_[:-3,:]
            print(channel,'wave',abs(p0).max(),'ric',*[float('%.3g'%abs(y[mask]).max()) for y in err],flush=True)
        if i==0:gb=t0
        else:csrc=grid.cotton(gb,opt,P)
        gc=tuple(y+1j*1e-20*h for y,h in zip(opt,gs[2-i]))
        c=src(gc,P,i)[0].imag*1e20
        if check:print('scalar source',abs(c).max())
        delta=grid.wave(c,i==1)
        sp.append(delta)
        S-=src(gc,P+1j*1e-20*delta,i)[1].imag*1e20
    return grid,U,V,-S,csrc,opt[0],sp
def mixed(step,sign=1,show=True):
    G,U,V,P,T,g,_=step
    a=G.a
    old=regular.source
    try:
        regular.source=lambda *args: G.convert(P+sign*T,g)
        XY=solve_regular(G.a,G.n,G.l,'GB',0)
    finally:regular.source=old
    if show:
        end=G.end[0]
        value=lambda Y,factor: [factor*(end@Y[k]) for k in ('e','f','v','omega')]
        e,b,v,o=value(U,64)
        E,B,VV,O=value(V,64)
        z,F,w,W=value(XY,1)
        logk=z-F/2-w-e*E+b*B/2+2*v*VV
        print('sign',sign,'logk spread',np.ptp(logk),'o spread',np.ptp(W),'axis',XY['axis_err'],'curl',XY['curl_err'],'constraint',XY['constraint_err'],'mass',XY['mass'], 'F',F[0],flush=True)
    return XY
