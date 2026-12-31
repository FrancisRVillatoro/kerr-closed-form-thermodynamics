"""Recompute both collocation spaces from scratch. No .npz cache is used."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import sys, csv, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from functools import partial
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'metric'),str(ROOT/'cold')]
import numpy as np
from numpy.polynomial import chebyshev as cheb
import metric as m, validation as v, fields, regular
from build_grid import jobs
from independent import reconstruct,curvature

REF={(36,19,0),(36,19,100),(48,22,0),(48,22,128),(40,20,0),(40,20,128)}
ORIGINAL=list(dict.fromkeys(jobs()))
PILOT=[(.5,40,20,'both',0),(.9,48,22,'both',0),(.99,48,22,'both',0)]
EXTRA=[(q,n,22,'both',0) for q in (.995,.999,.9999,.99999) for n in (16,32,48,64)]
EXTRA.extend((q,48,22,'both',p) for q in (.999,.9999,.99999) for p in (32,128))
CHARTS={(.8,48,22,'GB',0),(.9,48,22,'CS',128),(.9,48,22,'both',0),
        (.99,48,22,'both',128),(.995,40,20,'both',0)}
OBS=('mu','deltaJ_max','kappa','Omega','area_quarter','area_seed_quarter','Wald','entropy',
     'M_pot','J_pot','k_seed','o_seed','T2','mass',
     'Wald_native','area_quarter_native','entropy_native','Omega_native','kappa_native')
NODAL=('e','f','v','omega','h')
def category(j):
    a,n,l,ch,o=j
    if j in EXTRA: return 'stress'
    if (n,l,o) in REF: return 'table' if n==36 else 'reference'
    return 'refinement'

def write(folder,name,rows):
    if not rows:return
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/(name+'.csv')).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader()
        writer.writerows(rows)

def axis_check(g,factored):
    """Trace of the *actual* twist interpolant. Use extended barycentric weights.
    Extrapolate p(x)=x F(x^2), not an even interpolant of the twist data.
    """
    ext=np.longdouble
    x=g['x'].ravel().astype(ext); l=len(x)
    w=(1-x*x)
    u=x*x
    A=u[:,None]-u[None,:]
    np.fill_diagonal(A,1)
    L=1/np.prod(A,axis=1)/w
    L/=L.sum()
    L/=x
    raw=g['z' if factored else 'h'].astype(ext)@L
    trace=(1-ext(1)**2)*raw if factored else raw
    # Compare to evaluation via the odd Chebyshev expansion in binary64.
    C=m.polys(g['x'].ravel(),2*l)[:,1::2]
    endpoint=np.ones(l)@np.linalg.inv(C)
    alt=g['z' if factored else 'h']@endpoint
    n=g['n']; a=g['a'];t=(1+np.sqrt(1-a*a))/g['r'][:,0]
    c=np.linalg.solve(m.polys(2*t-1,n),np.array(trace,float)/t)
    y=np.cos(np.linspace(0,np.pi,16*n+1))
    vals=(1+y)/2*cheb.chebval(y,c)
    return dict(twist_axis_nodes=float(max(abs(trace))),twist_axis_horizon=abs(c.sum()),
                twist_axis_sample=float(max(abs(vals))),
                odd_trace_eval_gap=float(max(abs(raw-alt))),
                odd_trace_scale=float(max(abs(raw))),twist_size=float(np.max(abs(g['h']))))

def chart_tests(g,c,meta):
    a=g['a'];s=np.sqrt(1-a*a); b=1+s
    for dr,x in [(.053,.43),(.18,.88),(.7,-.81),(3.1,-.28)]:
        r=b+dr
        A=curvature(*v.local_jets(g,c,r,x))[-1].imag/1e-22
        B=curvature(*reconstruct(g,r,x,1e-21j))[-1].imag/1e-21
        trans=np.eye(4); trans[0,1]=-(r*r+a*a)/(dr*(dr+2*s));trans[3,1]=-a/(dr*(dr+2*s))
        yield dict(**meta,y=dr,x=x,chart_gap=np.max(abs(A-trans.T@B@trans)))

def analyze(j):
    tic=perf_counter()
    a,n,l,ch,order=j; b=1+np.sqrt(1-a*a)
    meta=dict(q=a,n=n,l=l,sector=ch,order=order,group=category(j))
    # Same 12 locations as the earlier experiment, scalar differentiated
    # independently by mpmath in validation.tensor and Gauss of order 160.
    rs=np.array([b+y for y,x in v.points]); xs=np.array([x for y,x in v.points])
    qs=m.scalar(a,rs,xs,160).T
    meshes=[]; probes=[]; charts=[]; fields_by_scheme=[]
    for name,method in [('odd',fields.solve),('factored',regular.solve_regular),
                        ('unscaled',partial(regular.solve_regular,balanced=False))]:
        g=method(*j)
        for k,z in g.items():
            if k!='sector' and not np.isfinite(z).all():raise ArithmeticError((j,k))
        if name!='odd':assert np.array_equal(g['h'],(1-g['x']**2)*g['z'])
        c=v.coefficients(g)
        obs=v.observables(g,c)
        y,u=np.polynomial.legendre.leggauss(71)
        I=u@v.basis(y,2*l)[:,::2]@c[0].sum(axis=0)
        obs.update(I=I,T2=obs['kappa']/(2*np.pi),mass=g['mass'],k_seed=g['k'],o_seed=g['o'])
        obs.update(Wald_native=g['wald'],area_quarter_native=g['area'],entropy_native=g['entropy'],
                   Omega_native=g['Omega'],kappa_native=g['kappa'])
        obs.update(axis_check(g,name!='odd'))
        pts=[v.tensor(g,c,p,z) for p,z in zip(v.points,qs)]
        for y,x in v.points:
            assert np.min(abs(g['r'].ravel()-b-y))>1.e-12 or np.min(abs(g['x'].ravel()-abs(x)))>1.e-12
        worst={key:max(p[key] for p in pts) for key in list(pts[0])[2:]}
        ident=dict(**meta,scheme=name)
        if j in CHARTS: charts.extend(chart_tests(g,c,ident))
        if not np.isfinite(list(obs.values())+list(worst.values())).all():raise ArithmeticError(j)
        meshes.append(dict(**ident,**obs,**worst))
        probes.extend([dict(**ident,**p) for p in pts])
        fields_by_scheme.append({k:g[k] for k in NODAL})
    gaps={k:np.max(abs(fields_by_scheme[0][k]-fields_by_scheme[1][k])) for k in NODAL}
    assert gaps['e']==0
    gaps.update({k:abs(meshes[0][k]-meshes[1][k]) for k in OBS})
    print(j,'t=%.2f'%(perf_counter()-tic),'axis=%.2g'%meshes[0]['twist_axis_sample'],
          'Ricci=%.2g/%.2g'%(meshes[0]['ricci_H'],meshes[1]['ricci_H']),
          'dS=%.2g'%gaps['entropy'],flush=True)
    keep=category(j) in ('table','reference')
    return meshes,probes,dict(**meta,**gaps),charts,fields_by_scheme if keep else None

def main(folder,workers=2):
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    assert len(ORIGINAL)==119 and len(set(ORIGINAL+EXTRA))==len(ORIGINAL)+len(EXTRA)
    todo=PILOT+[j for j in ORIGINAL+EXTRA if j not in PILOT]
    mesh=[]; probes=[]; gaps=[]; charts=[]; pairs=[]; store={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j,(rows,pts,delta,views,nodes) in zip(todo,pool.map(analyze,todo)):
            mesh.extend(rows); probes.extend(pts); gaps.append(delta); charts.extend(views)
            if nodes is not None:store[j]=(rows,nodes)
    assert len(store)==56
    for j,(rows,nodes) in store.items():
        if j[-1]==0:continue
        other,values=store[(*j[:-1],0)]
        for i,r in enumerate(rows):
            rec={k:r[k] for k in ('q','n','l','sector','order','group','scheme')}
            rec.update({k:float(np.max(abs(nodes[i][k]-values[i][k]))) for k in NODAL})
            rec.update({k:abs(r[k]-other[i][k]) for k in OBS})
            pairs.append(rec)
    assert len(pairs)==84
    for name,rows in [('mesh',mesh),('points',probes),('schemes',gaps),('sources',pairs),('charts',charts)]:
        write(folder,name,rows)
    print('Jobs, solutions, interior evaluations, chart comparisons',len(todo),len(mesh),len(probes),len(charts))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    main(args.out,args.workers)
