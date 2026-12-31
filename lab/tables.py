"""Recreate numerical tables in Section 8 and the Supplemental Material from generated data."""
from pathlib import Path
from math import pi
import csv
root=Path(__file__).resolve().parent
def read(p):
    with (root/p).open() as f:return list(csv.DictReader(f))
def emit(name,header,rows):
    path=root/'tables'
    path.mkdir(exist_ok=True)
    with (path/(name+'.csv')).open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(header.split())
        for row in rows:
            print(*row)
            out.writerow(row)
thermal=read('thermo/results/hamiltonian.csv')
pairs=[]
for s in ('1','0.6','0.5','0.001'):
    for r in thermal:
        if r['s']==s and r['N']=='80':
            E=float(r['E_closed'])
            W=float(r['W_explicit'])/pi
            A=float(r['A_quarter_at_fixed_charges'])/pi
            S=(1+float(s))*E/float(s)
            assert abs(A+W-S)<1e-12
            pairs.append([s,r['channel'],*['%.10f'%v for v in [E,W,A,S]]])
assert len(pairs)==8
emit('scalar','s channel E W_over_pi A_over_4pi S_over_pi',pairs)
errs=[]
for n in ('40','80'):
    fields=['pairing_error','gradient_error','Noether_error','Hamiltonian_error','scalar_error']
    errs.append([n,*['%.6e'%max(float(r[k]) for r in thermal if r['N']==n) for k in fields]])
emit('residuals','N '+' '.join(fields),errs)
metrics=[]
for r in read('axis/results/mesh.csv'):
    if (r['scheme']=='factored' and r['group']=='reference' and r['order']=='0' and
        r['sector']=='both' and r['q'] in ('0.5','0.9','0.99','0.995')):
        metrics.append([r['q'],*['%.8f'%float(r[k]) for k in ['mu','T2','Omega','area_quarter','entropy']]])
assert len(metrics)==4
emit('metric','q mu T2 Omega2 A2_over4 S2',metrics)
flags=[]
for k in ('A','S'):
    for r in read('axis/results/balls.csv'):
        if r['outside_'+k]=='1':
            n=r[k+'_print']
            flags.append([k,r['q'],r['sector'],n,'%.8f'%float(r[k].strip('[]').split()[0]),.5/10**len(n.split('.')[1])])
assert len(flags)==4
emit('comparison','quantity q sector printed analytic half_unit',flags)
# The next check is separate from all field-equation quadratures.
from math import log,sqrt
for i,k in enumerate(['GB','CS']):
    rows=[r for r in read('cold/finite.csv') if r['channel']==k]
    a,b=rows[6:8]
    def slope(key):
        return (float(a[key])/float(a['s'])-float(b[key])/float(b['s']))/log(10)
    print(k,'s log(1/s) in I, s^3 log s in mu',-slope('B_diff'),slope('mass_diff'))
    assert abs(-slope('B_diff')-[3*sqrt(2)/16,0][i])<.001
    assert abs(slope('mass_diff')-[1/16-3*sqrt(2)/64,3/16][i])<.001
