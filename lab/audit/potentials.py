"""Independent check of Rout & Altschul v1, Tables VII and VIII, pure sectors.
Use differentiation with respect to s by Taylor jets with interval coefficients.
Retain zeros in the printed significands, including in scientific notation.
"""
from pathlib import Path
import csv
from decimal import Decimal
from flint import arb,arb_series,acb,ctx
ctx.prec=220
omega=['2.614e-2 5.161e-2 7.551e-2 9.640e-2 1.116e-1 1.154e-1 9.406e-2 4.395e-3 -3.665e-1',
       '-3.968e-2 -8.005e-2 -1.220e-1 -1.666e-1 -2.162e-1 -2.747e-1 -3.522e-1 -4.788e-1 -8.035e-1']
kappa=['0.15050 0.14575 0.13793 0.12730 0.11474 0.10276 0.09937 0.13484 0.38593',
       '2.984e-3 1.215e-2 2.817e-2 5.243e-2 8.745e-2 1.382e-1 2.158e-1 3.520e-1 6.951e-1']
root=Path(__file__).resolve().parents[1]
with (root/'axis/results/mesh.csv').open() as f:
    data=list(csv.DictReader(f))

def evaluate(j):
    q0=arb(j)/10
    s0=(1-q0*q0).sqrt()
    s=arb_series([s0,1],prec=2)
    q=(1-s*s).sqrt()
    h=1+s
    t=s.acos()
    L=(s/(t/2).cos()).log()
    # Independent quadrature: integrate log cos(z) and log cos(z/2) separately.
    def value(c):
        y=acb.integral(lambda v,analytic:(t[0]*v/c).cos().log(analytic=analytic),0,1,
                       rel_tol=1e-42,abs_tol=1e-42)
        assert y.imag.contains(0) and y.is_finite()
        return y.real
    I=arb_series([t[0]*(value(1)-value(2)),-L[0]/q0],prec=2)
    R=4*s**8-4*s**7-12*s**6+13*s**5+13*s**4-18*s**3-s**2+4*s+4
    P=1080*s**5-1620*s**4-3228*s**3+848*s**2+1501*s-9
    E=R/(64*h*q**8)-s*(s-1)**2*(s+3)*t/(32*h*q**9)+s*(5-2*s*s)*L/(32*q**10)-3*I/(32*q**11)
    D=P/(6720*h*q**4)+(16*s**4-12*s**2+1)*t/(40*q**5)+(16*s**5-20*s**3+5*s)*L/(20*q**6)
    for u in [(E+D)/2,(E-D)/2]:
        A=u[0]
        B=u[1]
        yield 16*q0*(s0*h[0]*B-(1-s0)*A)/(s0*h[0]),16*((1-s0+s0**2)*A-s0*q0**2*B)/(s0*h[0])

def main():
    flags=[0,0]
    errs=[]
    with Path(__file__).with_suffix('.csv').open('w',newline='') as fp:
        out=csv.writer(fp)
        out.writerow(['q','sector','quantity','v1','predicted','half_last_unit','difference','outside','max_grid_gap'])
        for j in range(1,10):
            for i,vals in enumerate(evaluate(j)):
                name=['GB','CS'][i]
                rows=[r for r in data if r['group']=='table' and r['scheme'] in ['odd','factored']
                      and r['sector']==name and r['q']==f'0.{j}']
                assert len(rows)==4
                for m,(key,table) in enumerate([('Omega',omega),('kappa',kappa)]):
                    v=vals[m]
                    s=table[i].split()[j-1]
                    h=arb(10)**int(Decimal(s).as_tuple().exponent)/2
                    gap=arb(s)-v
                    assert v.rad()<arb('1e-25')
                    assert abs(gap)>h or abs(gap)<h
                    flag=int(abs(gap)>h)
                    flags[m]+=flag
                    e=max(float(abs(arb(float(r[key]))*64-v)) for r in rows)
                    errs.append(e)
                    out.writerow([str(j/10),name,key,s,v.str(26),h.str(6),gap.str(17),flag,e])
                    if flag:print(j/10,name,key,s,v.str(14),'half-width',float(h))
    print("outside (Omega,kappa)",flags,"max grid difference",max(errs))
    assert max(errs)<1e-9
    assert flags==[0,0]
if __name__=='__main__':main()
