"""Audit CSV coverage and regenerate benchmarks without stored solver arrays."""
from experiment import ROOT, ORIGINAL, EXTRA, write, v, np, category
from flint import arb
from pathlib import Path
import seed, mpmath as mp
import csv, argparse, hashlib
import bounds
SCHEMES=('odd','factored','unscaled')
COMMON='q n l sector order '
KER='vacuum source ricci_H ricci_Q src_gap null_identity null_error normalized'
HEAD={'points':COMMON+'y x '+KER,
      'mesh':COMMON+'mu deltaJ_max M_asymptotic_gap angular_leakage kappa Omega k_spread o_spread area_quarter area_seed_quarter Wald entropy M_pot J_pot M_pot_gap J_pot_gap M_ham_gap kappa_gap Omega_gap entropy_gap Wald_gap area_gap axis constraint curl '+KER}
HISTORICAL={'mesh':'c7a589d961f95d0caa84108249a67a7951fec9744a6e34e387ae42f0f2b58b82',
            'points':'053bb0a1dc6d4c6e0a730e964bfd5deb2f52d9a3f6b36b6dba12a988630fb059'}
def read(folder,name):
    with (folder/(name+'.csv')).open() as fp:return list(csv.DictReader(fp))

def historical(rows,name):
    lines=sorted(','.join(r[k] for k in HEAD[name].split()) for r in rows
                 if r['scheme']=='odd' and r['group']!='stress')
    digest=hashlib.sha256(('\n'.join(lines)+'\n').encode()).hexdigest()
    print(name,len(lines),'old numerical text identical:',digest==HISTORICAL[name],digest)

def job(r):return float(r['q']),int(r['n']),int(r['l']),r['sector'],int(r['order'])
def mx(rows,col):return max(abs(float(r[col])) for r in rows)
def audit(folder):
    expected={'mesh':423,'points':5076,'charts':60,'sources':84,'schemes':141,
              'refined_lu':18,'negative':3,'superposition':2,'rank_one':3}
    db={k:read(folder,k) for k in expected}
    for name,rows in db.items():
        assert len(rows)==expected[name],(name,len(rows))
        for r in rows:
            assert all(np.isfinite(float(z)) for k,z in r.items()
                       if k not in ('scheme','sector','group','variant'))
    mesh=db['mesh'];pts=db['points']
    historical(mesh,'mesh');historical(pts,'points')
    lookup={(job(r),r['scheme']):r for r in mesh}
    assert set(lookup)=={(j,s) for j in ORIGINAL+EXTRA for s in SCHEMES}
    grid={(job(r),r['scheme'],float(r['y']),float(r['x'])):r for r in pts}
    assert len(grid)==len(pts)
    for (j,s),r in lookup.items():
        assert r['group']==category(j)
        values=[grid[j,s,y,x] for y,x in v.points]
        for k in KER.split():assert float(r[k])==mx(values,k)
        if s!='odd':assert float(r['twist_axis_sample'])==0.
    assert {job(r) for r in db['schemes']}==set(ORIGINAL+EXTRA)
    assert {(job(r),r['scheme']) for r in db['sources']}=={
        (j,s) for j,s in lookup if category(j) in ('table','reference') and j[-1]>0}
    assert mx(db['charts'],'chart_gap')<2e-7
    controls=db['negative']
    assert float(controls[0]['ricci_H'])<1.e-4
    assert min(float(r['ricci_H']) for r in controls[1:])>1.e-2
    assert min(float(lookup[(.99,48,6,'both',0),s]['ricci_H']) for s in SCHEMES)>1
    assert min(float(lookup[(.99999,64,22,'both',0),s]['ricci_H']) for s in SCHEMES)>.01
    cols=('twist_axis_sample odd_trace_eval_gap axis constraint curl vacuum src_gap null_identity '
          'null_error ricci_H ricci_Q normalized deltaJ_max M_asymptotic_gap angular_leakage '
          'k_spread o_spread M_ham_gap M_pot_gap J_pot_gap kappa_gap Omega_gap '
          'area_gap Wald_gap entropy_gap').split()
    output=[]
    for s in SCHEMES:
        for group in ('all_56','table'):
            rows=[r for r in mesh if r['scheme']==s and (r['group']=='table'
                  or (group=='all_56' and r['group']=='reference'))]
            assert len(rows)==(56 if group=='all_56' else 36)
            for k in cols:
                z=max(rows,key=lambda r:abs(float(r[k])))
                assert mx(rows,k)<(1.e-7 if group=='all_56' else 2.e-9),(s,group,k)
                output.append(dict(scheme=s,selection=group,diagnostic=k,maximum=mx(rows,k),
                                   q=z['q'],sector=z['sector'],n=z['n'],l=z['l'],order=z['order']))
    write(folder,'maxima',output)
    # The source inputs are the only change in these pairs. Wald used for
    # comparisons must be the native one, not the common HPS re-evaluation.
    for row in db['sources']:
        assert max(float(row[k]) for k in ('e','f','v','h','omega','Wald_native',
                                            'entropy_native','kappa','Omega','mu'))<1.e-8
    for row in db['schemes']:
        if row['group'] in ('table','reference'):
            for k in ('e','f','v','h','omega','mu','T2','kappa','Omega','area_quarter','entropy'):
                assert float(row[k])<1.e-8
    return lookup

def from_double(t):
    n,d=float(t).as_integer_ratio()
    return arb(n)/arb(d)
def upper(z):return np.nextafter(float(abs(z).upper()),np.inf)
def table(folder,lookup):
    balls=[];comp=[];counts=[0,0,0]
    for j in range(1,10):
        for k,vals in enumerate(bounds.evaluate(j)):
            ch=('GB','CS')[k]; a,b=bounds.A[k].split()[j-1],bounds.S[k].split()[j-1]
            pub=(arb(a),arb(b),arb(b)-arb(a)/4)
            toler=(bounds.half(a),bounds.half(b),bounds.half(b)+bounds.half(a)/4)
            flags=[bounds.flag(u-z,t) for u,z,t in zip(pub,vals,toler)]
            counts=[u+z for u,z in zip(counts,flags)]
            assert all(z.is_finite() and z.rad()<arb('1e-24') for z in vals)
            balls.append(dict(q=j/10,sector=ch,A_print=a,S_print=b,
                              A=vals[0].str(30),S=vals[1].str(30),W=vals[2].str(30),
                              outside_A=flags[0],outside_S=flags[1],outside_W=flags[2]))
            for scheme in SCHEMES:
                for p in (0,100):
                    r=lookup[(j/10,36,19,ch,p),scheme]
                    out=dict(q=j/10,sector=ch,scheme=scheme,order=p)
                    for i,(tag,key,scale) in enumerate([('A','area_quarter',256),
                                                       ('S','entropy',64),('W','Wald',64)]):
                        for suffix in ('','_native'):
                            z=scale*from_double(r[key+suffix])
                            gap=upper(z-vals[i])
                            out[tag+suffix]=float(z)
                            out['gap_'+tag+suffix]=gap
                            out['outside_'+tag+suffix]=bounds.flag(pub[i]-z,toler[i])
                            assert out['outside_'+tag+suffix]==flags[i]
                            if scheme!='unscaled':assert gap<5e-10
                    comp.append(out)
    assert counts==[2,2,0]
    write(folder,'balls',balls);write(folder,'table',comp)
    for s in SCHEMES:
        print(s,'max |A,S,W| gaps then native',*[mx([r for r in comp if r['scheme']==s],k)
              for k in ('gap_A','gap_S','gap_W','gap_A_native','gap_S_native','gap_W_native')])
    print('Out of rounding bins A S W (18 comparisons each)',counts)

def seed_checks(folder,lookup):
    # Thermal response enters the independent *mass predictor*, never the solve.
    rec=[]
    with mp.workdps(55):
        for q in (.5,.8,.9,.99,.995):
            s=np.sqrt(1-q*q)
            I,W=seed.integrate(s,36); I2,W2=seed.integrate(s,24)
            t=mp.sqrt(1-mp.mpf(q)**2)
            E=np.array(seed.energies(t),float)
            Ep=np.array([mp.diff(lambda z:seed.energies(z)[j],t) for j in range(2)],float)
            mu=(s**2*(I+W/(1+s))-(1+s*s)*E+s*(1-s*s)*Ep)/(2*(2-s*s))
            J=q*(3*E-s*(1+s)*Ep)/2
            for (j,scheme),r in lookup.items():
                if j[0]!=q or category(j) not in ('table','reference'):continue
                idx={'GB':[0],'CS':[1],'both':[0,1]}[j[3]]
                def channel(z):return float(np.sum(z[idx]))
                rec.append(dict(q=q,n=j[1],l=j[2],sector=j[3],order=j[4],scheme=scheme,
                                I_kernel=channel(I),mu_predicted=channel(mu),J_pot_predicted=channel(J),
                                I_quad_gap=abs(channel(I-I2)),W_quad_gap=abs(channel(W-W2)),
                                I_gap=abs(channel(I)-float(r['I'])),
                                W_gap=abs(np.pi*channel(W)-float(r['Wald_native'])),
                                mu_gap=abs(channel(mu)-float(r['mu'])),
                                J_pot_gap=abs(channel(J)-float(r['J_pot']))))
    for k in ('I_quad_gap','W_quad_gap','I_gap','W_gap','mu_gap','J_pot_gap'):
        print(k,mx(rec,k));assert mx(rec,k)<1.e-8
    write(folder,'seed',rec)

def main(folder):
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    lookup=audit(folder);table(folder,lookup);seed_checks(folder,lookup)
    print('All numerical and coverage checks passed.')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    main(parser.parse_args().out)
