"""Check printed values, interval comparisons, collocation and Ritz data after a full run."""
import csv
from decimal import Decimal as D
from pathlib import Path
from collections import Counter
import re
root=Path(__file__).resolve().parents[1]
lab=root/'lab'
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
def index(rows):return {(r['q'],r['sector']):r for r in rows}
def dec(s):
    v=D(s)
    return (v,v.as_tuple().exponent)
def width(s):return D(10)**dec(s)[1]/2
def enclosure(s):
    v,rad=s.strip('[]').split(' +/- ')
    return D(v),D(rad)
def diff(v,p,w):
    c,e=enclosure(v)
    assert abs(abs(c-p)-w)>e
    return int(abs(c-p)>w)
table=index(read(root/'refs/printed.csv'))
balls=index(read(lab/'axis/results/balls.csv'))
ints=read(lab/'audit/potentials.csv')
assert len(table)==len(balls)==18 and len(ints)==36
flags=Counter()
for r in ints:
    col=r['quantity']
    v=table[r['q'],r['sector']][col]
    assert dec(v)==dec(r['v1'])
    flags[col]+=diff(r['predicted'],D(v),width(v))
for k,r in balls.items():
    p=table[k]
    for col in ['A','S']:
        assert dec(p[col])==dec(r[col+'_print'])
        flags[col]+=diff(r[col],D(p[col]),width(p[col]))
    flags['W']+=diff(r['W'],D(p['S'])-D(p['A'])/4,width(p['S'])+width(p['A'])/4)
assert dict(flags)==dict(A=2,S=2,W=0,Omega=0,kappa=0)
print('72 printed values and 18 derived bins. Outside:',flags)
mesh=read(lab/'axis/results/mesh.csv')
points=read(lab/'axis/results/points.csv')
print('Solutions, point evaluations',len(mesh),len(points))
assert len(mesh)==423 and len(points)==5076
m={tuple(r[i] for i in ['q','n','l','sector','order','group','scheme']):r for r in mesh}
assert len(m)==len(mesh)
for group in ['reference','stress']:
    a=[k for k in m if k[-1]=='odd' and (k[-2] in ('table','reference') if group=='reference' else k[0]=='0.99999' and k[1:3]==('64','22'))]
    print(group,len(a))
    for k0 in ['mu','T2','Omega','area_quarter','entropy']:
        print(k0, max(abs(float(m[k][k0])-float(m[k[:-1]+('factored',)][k0])) for k in a))
    for s in ['odd','factored']:
        print(s,'max. |entropy error|, maxima of two Ricci residuals',*[max(abs(float(m[k[:-1]+(s,)][j])) for k in a) for j in ('entropy_gap','ricci_H','ricci_Q')])
ritz=read(root/'extra/ritz.csv')
assert len(ritz)==72
for n,L in [(16,16),(40,32),(96,52),(192,62)]:
    group=[r for r in ritz if int(r['n'])==n and int(r['L'])==L]
    assert len(group)==18
    gap=[max(float(r[key]) for r in group) for key in ['abs_E_error','abs_Es_error']]
    print('Ritz maxima',n,L,*gap)
assert gap[0]<1.e-10 and gap[1]<1.e-7
data=read(lab/'cold/potentials.csv')
assert len(data)==14
edge=[r for r in data if D(r['s'])==D('1e-12')]
assert len(edge)==2
for field,tol in [('H3_0_minus_limit',2.4e-9),('H2_0_minus_limit',3.1e-9),('fixed_J_regular_remainder',1.e-9)]:
    err=max(abs(float(r[field])) for r in edge)
    print(field,err)
    assert err<tol
print('All comparison checks completed.')
