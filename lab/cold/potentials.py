"""Fixed intensive data, scale conversion and asymptotic constants.

Compare the normalization and figures of Lam, Horowitz & Yunes
(arXiv:2608.05268v2). The values in their Eq. (40) refer to dCS.
"""
from pathlib import Path
import csv
import numpy as np
import mpmath as mp
import sympy as sp
from seed import energies,integrate
from finite import finite

def verify_algebra():
    s,E,dE,W,I=sp.symbols('s E dE W I')
    h=1+s
    c2=1-s*s
    mu=(s**2*(I+W/h)-(1+s*s)*E+s*c2*dE)/(4-2*s*s)
    dm=E/2-mu
    cdJ=c2*(3*E-s*h*dE)/2
    assert sp.cancel(2*((1+c2)*dm-cdJ)/s**2-(3*E+c2*dE-W/h-I))==0
    S,T=sp.symbols('S T',positive=True)
    H=1+S
    q=sp.sqrt(1-S*S)
    assert sp.simplify(sp.diff(q**sp.Rational(3,2)*sp.Function("e")(S),S)/sp.diff(S*sp.sqrt(q)/H,S)-
           H*q*(2*q*q*sp.diff(sp.Function("e")(S),S)-3*S*sp.Function("e")(S))/(2-2*S-S**2))==0
    q4=sp.acosh(1/S)/q
    for p in (1,2,3):
        q4=sp.factor(q4+S*q4.diff(S)/p)
    # Constant term and first logarithmic correction, analytically.
    assert sp.factor(q4-((6+9*S*S)*sp.acosh(1/S)-(11+4*S*S)*q)/(6*q**7)).subs(q,sp.sqrt(1-S)*sp.sqrt(1+S))==0
    assert (sp.log((1+q)/S)-sp.log(2/S)).series(S,0,2).removeO().simplify()==0
    L,a,b,p,w,d,alpha=sp.symbols('L a b p w d alpha')
    # W/h = E/s - A/h, and E has no s^2 log s term.
    energy=a+S*(b*L+p)+w*S**2
    deps=energy.diff(S)+energy.diff(L)/S
    Wdiv=(energy/S-(a/S+d*S*L)/H).series(S,0,2).removeO()
    comb=64*(3*energy+(1-S**2)*deps-Wdiv+alpha*S*L)
    coef=sp.expand(comb).coeff(S,1).coeff(L,1)
    assert sp.simplify(coef-64*(3*b+d+alpha))==0
    for vals,expected in [((sp.Rational(1,4),sp.Rational(1,4),3*sp.sqrt(2)/16),64+12*sp.sqrt(2)),
                          ((0,sp.Rational(3,4),0),48)]:
        assert sp.simplify(coef.subs(dict(zip((b,d,alpha),vals)))-expected)==0
    print("Q4:",sp.simplify(q4))
    print("Coefficient of s log s in H3:",coef)
    return sp.lambdify(S,q4,'mpmath')

def main():
    mp.mp.dps=72
    q4=verify_algebra()
    pi=mp.pi
    root=mp.sqrt(2)
    B=[mp.mpf(float(b)) for b in finite(28,32)]
    base=(2+3*mp.catalan)/32
    dif=pi/80-mp.mpf(3)/2240
    rows=[]
    for i,channel in enumerate(('GB','CS')):
        a=(base+(-1)**i*dif)/2
        gam=root*[1097,975][i]/2048
        Lam=-[1097,975][i]/(16*root)
        assert abs(Lam+64*gam)<mp.mpf('1e-68')
        b=[mp.mpf('0.25'),0][i]
        C=a-[mp.mpf(139)/336,mp.mpf(121)/672][i]-3*pi/64
        lead=64*(2*a+b+C-B[i]+gam*(mp.log(2)-mp.mpf(11)/6))
        H2=96*a-3*lead/2
        target=[32*a,96*a]
        for j in (0,1):
            ref=[['3.0','8.9'],['1.77','5.30']][i][j]
            assert abs(target[j]-mp.mpf(ref))<mp.mpf(['0.05','0.005'][i])
        print(channel,'M1, J1, H3(0), H2(0)',*[mp.nstr(t,14) for t in (32*a,96*a,lead,H2)])
        for label in ('0.8','0.4','0.01','1e-4','1e-6','1e-9','1e-12'):
            s=mp.mpf(label)
            u=mp.acosh(1/s)
            Q=mp.quad(lambda x: (1+s*mp.cosh(x))**(-4),[0,u,u+3,u+60])
            assert abs(q4(s)-Q)<mp.mpf('1e-57')
            q=mp.sqrt(1-s*s)
            E=energies(s)[i]
            Ep=mp.diff(lambda z:energies(z)[i],s)
            I,W=[mp.mpf(float(v[i])) for v in integrate(float(s),32)]
            H3=64*(3*E+q*q*Ep-W/(1+s)-I)-Lam*Q
            H2s=32*(3*E-s*(1+s)*Ep)-3*H3/2
            F2=lambda z:-(1-z*z)**mp.mpf('.75')*energies(z)[i]/4
            temp=lambda z:z*(1-z*z)**mp.mpf('.25')/(4*pi*(1+z))
            fixedJ=mp.diff(F2,s)/(-mp.diff(temp,s))/pi
            const=[mp.mpf(509)/1680+mp.log(2)/8-3*pi/128,-mp.mpf(493)/3360-3*pi/128][i]
            resid=fixedJ-b*mp.log(s)-const
            rows.append([channel,label,*[float(v) for v in (32*E,32*q*(3*E-s*(1+s)*Ep),Q,H3,H3-lead,H2s,H2s-H2,fixedJ,resid)]])
        print('last row',rows[-1])
        assert abs(H3-lead)<mp.mpf('1e-7') and abs(H2s-H2)<mp.mpf('2e-7')
        assert abs(resid)<mp.mpf('1e-9')
    with Path(__file__).with_suffix('.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['channel','s','M1','J1','Q4','H3_0','H3_0_minus_limit','H2_0','H2_0_minus_limit','fixed_J_S2_over_pi','fixed_J_regular_remainder'])
        out.writerows(rows)
if __name__=='__main__':main()
