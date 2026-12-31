"""Finite part of the mean determinant and of the mass in each channel."""
from pathlib import Path
import csv
import numpy as np
import mpmath as mp
from seed import field, quad, integrate, energies

gamma=np.array([1097.,975.])*np.sqrt(2)/2048
def finite(n,T):
    edge=[0,.003,.03,.15,.45,1]
    th,wt=quad(edge+[np.pi/2],n)
    x=np.cos(th)
    z=np.sin(th)
    wt=4/np.pi*wt*z
    y=1+1j*x
    p=y**-3
    d=.25+z**2*(-1/(4*y**2)-1/(4*y**3)+3/(4*y**4)+3/y**5)
    F=np.array([p.real*d.real,p.imag*d.imag])
    np.testing.assert_allclose(F@(wt*z),gamma,atol=2e-12,rtol=0)
    u,wu=quad(edge+list(range(2,T+1)),n)
    u=u[:,None]
    S=np.sinh(u)
    K=S*np.arctan(z/S)
    inner=F@(wt*(wu@(K-z)))
    inner[0]-=np.sum(wu*(K@(wt*p.real))/(2*(1+np.cosh(u[:,0]))))
    t,v=quad(list(range(-T,14)),n)
    C,H,_=field()(np.exp(t[:,None]),0,x)
    values=np.array([C.real*H.real,C.imag*H.imag])
    differ=values-(t[None,:,None]<0)*F[:,None,:]
    outer=(differ@(wt*z))@v
    return gamma*np.log(2)+inner+outer

def main():
    mp.mp.dps=75
    B=finite(28,32)
    print("B",*B)
    print("change from (18,25)",*(B-finite(18,25)))
    assert np.max(abs(B-finite(18,25)))<2e-8
    pi=mp.pi
    a=[((2+3*mp.catalan)/32+k*(pi/80-mp.mpf(3)/2240))/2 for k in (1,-1)]
    b=[mp.mpf('.25'),0]
    c=[(mp.mpf(29)/128+pi/8+33*mp.catalan/64-k*(19*pi/160+mp.mpf(19)/84))/2 for k in (1,-1)]
    w=[mp.mpf(7)/15+mp.log(2)/8+3*pi/128,mp.mpf(1)/30+3*pi/128]
    target=[(B[i]+w[i]+c[i]-3*a[i]/2)/4 for i in [0,1]]
    print("regular second order in mass",*[float(x) for x in target])
    rows=[]
    for p in (2,3,4,5,6,7,8,9,10,11,12):
        s=mp.mpf(10)**-p
        I,W=integrate(float(s),30)
        for i in [0,1]:
            E=energies(s)[i]
            Ep=mp.diff(lambda z:energies(z)[i],s)
            mu=(s**2*(I[i]+W[i]/(1+s))-(1+s*s)*E+s*(1-s*s)*Ep)/(4-2*s*s)
            reg=(mu+a[i]/4-b[i]*s/4)/s**2-(b[i]-gamma[i])*mp.log(s)/4
            est=I[i]+gamma[i]*mp.log(s)
            rows.append([float(s),('GB','CS')[i],B[i],float(est),float(est-B[i]),float(target[i]),float(reg),float(reg-target[i])])
            if p==12:
                print(rows[-1])
                assert abs(reg-target[i])<5e-9 and abs(est-B[i])<5e-9
    with Path(__file__).with_suffix('.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['s','channel','B','B_direct','B_diff','mass_constant','mass_direct','mass_diff'])
        out.writerows(rows)

if __name__=='__main__':
    main()
