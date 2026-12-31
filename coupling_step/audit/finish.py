from mixed import *
def complete(q,n,l,sign=1,verbose=False):
    base=setup(q,n,l,verbose)
    G,A,B=base[:3]
    AB=mixed(base,sign,verbose)
    x=G.x[0]
    def seed(mass,sect,data=None):
        a=q/mass**2
        k=np.sqrt(1-a*a); b=1+k
        S=(b*b+a*a*x*x)*mass**2
        X=4*b*b*mass**4/S
        omega=a/(2*mass*b);kappa=k/(2*mass*b)
        if sect=='K':return np.array([S,X,omega+x*0,kappa+x*0,mass+x*0])
        if data is None:data=solve_regular(a,n,l,sect,0)
        e,f,v,o=[G.end[0]@data[i] for i in ('e','f','v','omega')]
        fac=(1 if sect=='XY' else 64)
        relk=fac*(e-f/2-v)
        if sect=='XY':
            t,u=[64*G.end[0]@A[k] for k in ('f','v')]
            T,U=[64*G.end[0]@B[k] for k in ('f','v')]
            E,Z=[64*G.end[0]@y['e'] for y in (A,B)]
            relk+=(-E*Z+t*T/2+2*u*U+(E-t/2-u)*(Z-T/2-U))
        return np.array([2*fac*v*S,fac*f*X,fac*o/mass,relk*kappa,fac*data['mass']*mass+x*0])/mass**(8 if sect=='XY' else 4)
    ker=seed(1,'K')
    k1,k2=[np.imag(seed(1+1e-18j,'K'))/1e-18,None]
    z=J(1,1);a=q/(z*z);k=J(1-q*q,4*q*q,0,-20*q*q).chain(np.sqrt(1-q*q),.5/G.s,-.25/G.s**3); b=1+k
    S=(b*b+a*a*x*x)*z*z
    X=4*b*b*z**4/S
    k2=np.array([(f.v[3]+0*x) for f in [S,X,a/(2*z*b),k/(2*z*b),z]])
    g,c,u=seed(1,'GB',A),seed(1,'CS',B),seed(1,'XY',AB)
    pg=-g[-1];pc=-c[-1]
    eps=.00015
    deriv=[]
    for chan in ['GB','CS']:
        deriv.append(sum(f*seed(1+j*eps,chan) for f,j in [(1,-2),(-8,-1),(8,1),(-1,2)])/(12*eps))
    u0=u+pc*deriv[0]+pg*deriv[1]+pg*pc*k2
    pu=-u0[-1]
    g,c,u=g+pg*k1,c+pc*k1,u0+pu*k1
    MS=[]
    for t in (g,c,u):
        y,z=t[0]/ker[0],t[1]/ker[1]
        MS.extend([(y+z)*.5,(y-z)*.5])
    coef=np.linalg.solve(m.polys(x,2*l)[:,::2],np.stack(MS,axis=1))
    print('q,n,l',q,n,l,'AXIS DIFF',evaluate([1.0],coef).ravel()[5],'mixed O,k',u[2].mean(),u[3].mean(),'mixed spreads',np.ptp(u[2]),np.ptp(u[3]))
    return coef,u[2].mean(),u[3].mean()
def test(q,co):
    x,w=quad(72);w*=8*np.pi*(1+np.sqrt(1-q*q))
    m,d,M,D,L,R=evaluate(x,co).T
    print('area mixed',w@(L-d*D),'Rmix',min(R),max(R))
    print('eps^2 bias for eps=1e-3',1e-6*w@(.5*m*(d**2+D**2)+M*d*D-D*R),1e-6*w@(.5*M*(d**2+D**2)+m*D*d-d*R))
    print('Taylor areas',w@m,w@M)
    for e in [1e-3,1e-4]:
        def A(i,j):
            H=1+e*(i*m+j*M)+e**2*i*j*L; K=e*(i*d+j*D)+e**2*i*j*R
            return w@(np.sqrt(H**2-K**2)-1)
        vals=np.array([[A(i,j) for j in (1,-1)] for i in (1,-1)])
        print('eps',e,'A1,A2,Amixed',np.diff(-vals.mean(axis=1))[0]/(2*e),np.diff(-vals.mean(axis=0))[0]/(2*e),np.diff(np.diff(vals,axis=1),axis=0)[0,0]/(4*e**2))
