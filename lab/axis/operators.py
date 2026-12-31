"""Independent algebra, rank-one interpolation, negative and rounding controls."""
from experiment import ROOT, write, m, regular, fields, v, np, axis_check
from scipy.linalg import lu_factor,lu_solve
from scipy.linalg.lapack import dgecon
import sympy as sp
from pathlib import Path
import argparse

def algebra():
    x=sp.symbols('x',real=True)
    z=sp.Function('z')(x); w=1-x*x; h=w*z
    C,B,Ar,br,d,V,a,ax,er,ex=sp.symbols('C B Ar br d V a ax er ex')
    Ax=C-2*x/w
    def L(g):return w*g.diff(x,2)-2*x*g.diff(x)
    T=(L(h)-(d*Ar**2+w*Ax**2+V)*h)/w
    test=w*z.diff(x,2)-6*x*z.diff(x)+(-2-d*Ar**2-w*C**2+4*x*C-V)*z
    assert sp.cancel(T-test)==0
    cx=h.diff(x)+Ax*h
    assert sp.cancel(cx-w*z.diff(x)-(w*C-4*x)*z)==0
    assert sp.cancel((-d*er*w*br-w*ex*B-w*ax+(2*x+w*Ax)*a)/w
                     -(-d*er*br-ex*B-ax+C*a))==0
    # Toy counterexample. Integral of x^2/(1-x^2) on [-1+eps,1-eps].
    primitive=sp.atanh(x)-x
    assert sp.cancel(primitive.diff(x)-x*x/w)==0
    assert sp.limit(primitive,x,1,dir='-')==sp.oo
    assert sp.integrate(w*x*x,(x,-1,1))==sp.Rational(4,15)
    for l in (3,6,9):
        old=sum((j+1)*sp.chebyshevt(2*j+1,x) for j in range(l))
        new=old-old.subs(x,1)*x*sp.chebyshevt(2*l,x)
        q,r=sp.div(new,w,x)
        assert not r and sp.degree(q,x)==2*l-1 and sp.expand(q.subs(x,-x)+q)==0
    print('Exact angular and source identities, polynomial degree, counterexample: OK')

def jacobi(j,scheme,op):
    """Apply a test transformation only to the assembled coupled system."""
    module=m if scheme=='odd' else regular
    method=fields.solve if scheme=='odd' else regular.solve_regular
    solve=module.solve
    n,l=j[1:3]
    calls=[]
    def intercept(A,b):
        if b.size==2*n*l:
            calls.append(1)
            return op(A,b,solve)
        return solve(A,b)
    module.solve=intercept
    try:
        g=method(*j,**({} if scheme=='odd' else {'balanced':scheme=='factored'}))
    finally:module.solve=solve
    assert len(calls)==1
    return g

def rank_one(j):
    q,n,l,ch,o=j; size=n*l
    mats=[]
    def collect(A,b,solve):
        mats.append((A.copy(),b.copy()))
        return solve(A,b)
    old=jacobi(j,'odd',collect)
    reg=jacobi(j,'factored',collect)
    x=old['x'].ravel();w=1-x*x; r=old['r']
    # The correction for fixed nodal data is -p(1) x T_{2l}(x).
    endpoint=np.ones(l)@np.linalg.inv(m.polys(x,2*l)[:,1::2])
    y=2*l
    c1=m.polys(x,y+1)[:,-1]+x*m.polys(x,y+1,1)[:,-1]
    c2=2*m.polys(x,y+1,1)[:,-1]+x*m.polys(x,y+1,2)[:,-1]
    A,b=mats[0]; D,g=mats[1]
    s=np.sqrt(1-q*q);d=(r-1-s)*(r-1+s)
    S=r*r+q*q*x*x;H=r*r+q*q; N=H*H-q*q*d*w
    Nr=4*r*H-2*q*q*(r-1)*w;Bx=-2*q*(N-r*Nr)/(N*S)
    for k in range(n):
        U=slice(k*l,(k+1)*l); V=slice(size+k*l,size+(k+1)*l)
        A[U,V]-=np.outer(2*w*Bx[k]*c1,endpoint)
        A[V,V]-=np.outer(w*c2-2*x*c1,endpoint)
    rel=lambda X,Y:np.max(abs(X-Y))/max(np.finfo(float).tiny,np.max(abs(Y)))
    gaps={lab:rel(A[sl,sr],D[sl,sr]) for lab,sl,sr in
          [('Q',slice(size),slice(size)),('R',slice(size),slice(size,None)),
           ('P',slice(size,None),slice(size)),('T',slice(size,None),slice(size,None))]}
    gaps['rhs']=rel(b,g)
    # A manufactured highest-degree odd amplitude. The aliasing term is nonzero.
    xo=np.cos(np.arange(121)*np.pi/120)
    z=m.polys(x,2*l)[:,-1]; hr=w*z
    p=np.linalg.solve(m.polys(x,2*l)[:,1::2],hr)
    diff=m.polys(xo,2*l)[:,1::2]@p-(1-xo*xo)*m.polys(xo,2*l)[:,-1]
    alias=np.max(abs(diff-p.sum()*xo*m.polys(xo,2*l+1)[:,-1]))
    assert abs(p.sum())>.01 and alias<1.e-11
    assert max(gaps.values())<2.e-10,gaps
    return dict(q=q,n=n,l=l,sector=ch,order=o,**gaps,alias=alias,mock_trace=p.sum())

def diagnostics(g):
    a=g['a'];b=1+np.sqrt(1-a*a)
    c=v.coefficients(g); obs=v.observables(g,c)
    pts=v.points
    qs=m.scalar(a,np.array([b+y for y,x in pts]),np.array([x for y,x in pts]),160).T
    ricci=max(v.tensor(g,c,p,z)['ricci_H'] for p,z in zip(pts,qs))
    keys=['mu','kappa','Omega','entropy','entropy_gap','kappa_gap','Omega_gap',
          'constraint','curl','axis','deltaJ_max','M_asymptotic_gap']
    return dict(ricci_H=ricci,**{k:obs[k] for k in keys})

def mutants():
    j=(.9,32,14,'both',0)
    q,n,l,ch,o=j
    x,_,_,ox,_=m.angles(l)
    for mode in ('correct','opposite_twist_source','missing_angular_drift'):
        def mutation(A,b,solve):
            k=n*l
            if mode=='opposite_twist_source':b[k:]*=-1
            if mode=='missing_angular_drift':
                A[k:,k:]+=np.kron(np.eye(n),4*x[:,None]*ox)
            return solve(A,b)
        g=jacobi(j,'unscaled',mutation)
        tests=diagnostics(g)
        if mode=='correct':assert tests['ricci_H']<1.e-4
        else:assert tests['ricci_H']>1.e-2 and tests['constraint']>1.e-6
        yield dict(q=q,n=n,l=l,sector=ch,order=o,variant=mode,
                   trace=axis_check(g,True)['twist_axis_nodes'],**tests)

def refine(j,scheme):
    q,n,l,ch,o=j
    out=dict(q=q,n=n,l=l,sector=ch,order=o,scheme=scheme)
    def improve(A,b,solve):
        x=solve(A,b)
        lu,pivot=lu_factor(A)
        rcond,info=dgecon(lu,np.linalg.norm(A,1))
        assert not info
        out['cond1_est']=1/rcond
        E=np.longdouble
        Ae=A.astype(E);be=b.astype(E);xe=x.astype(E)
        def record(key):
            err=abs(be-Ae@xe)
            den=abs(be)+abs(Ae)@abs(xe)
            out['residual_'+key]=float(np.max(err))
            out['backward_'+key]=float(np.max(err/np.maximum(den,np.finfo(E).tiny)))
        record('before')
        for _ in range(2):
            r=be-Ae@xe
            xe+=lu_solve((lu,pivot),r.astype(float)).astype(E)
        xe=xe.astype(float).astype(E)
        record('after')
        out['nodal_correction']=float(np.max(abs(xe-x)))
        return xe.astype(float)
    g=jacobi(j,scheme,improve)
    out.update(diagnostics(g))
    return out

def linearity(scheme):
    method=fields.solve if scheme=='odd' else regular.solve_regular
    vals=[method(.9,40,18,ch,64) for ch in ('GB','CS','both')]
    keys='e f v h omega mass kappa Omega entropy area wald'.split()
    gaps={k:float(np.max(abs(vals[2][k]-vals[0][k]-vals[1][k]))) for k in keys}
    assert max(gaps.values())<1.e-8
    zero=method(0.,24,12,'CS',0)
    assert all(np.max(abs(zero[k]))==0 for k in keys)
    return dict(scheme=scheme,**gaps)

def main(folder):
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    algebra()
    test=[(.5,16,6,'both',0),(.9,24,14,'GB',64),(.99,32,22,'CS',0)]
    write(folder,'rank_one',[rank_one(j) for j in test])
    write(folder,'negative',list(mutants()))
    write(folder,'superposition',[linearity(s) for s in ('odd','factored')])
    recs=[]
    print('Additional mantissa bits for residual',np.finfo(np.longdouble).nmant-np.finfo(float).nmant)
    test=[(.8,36,19,'CS',0),(.9,48,22,'both',128),(.99,48,22,'both',0),
          (.995,40,20,'both',128),(.99,48,6,'both',0),(.9999,48,22,'both',0)]
    for j in test:
        for s in ('odd','factored','unscaled'):
            out=refine(j,s)
            print(j,s,'S_gap',out['entropy_gap'],'backward',out['backward_before'],out['backward_after'],flush=True)
            recs.append(out)
    write(folder,'refined_lu',recs)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    main(parser.parse_args().out)
