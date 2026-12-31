"""Ball-arithmetic tests of the pure entries in Rout and Altschul IX and X, arXiv:2611.04945v1."""
from flint import acb, arb, ctx
from pathlib import Path
import csv
ctx.prec=220
A=['-61.540 -61.431 -61.232 -60.908 -60.384 -59.486 -57.745 -53.548 -37.939',
   '-0.25783 -1.0457 -2.4091 -4.4310 -7.2452 -11.055 -16.142 -22.704 -28.422']
S=['7.6307 7.5890 7.5198 7.4244 7.3081 7.1883 7.1238 7.3474 9.2848',
   '0.05004 0.2041 0.4752 0.8888 1.492 2.373 3.723 6.038 11.38']
def integrate(f):
    v=acb.integral(f,0,1,rel_tol=1e-38,abs_tol=1e-38)
    assert v.imag.contains(0) and v.is_finite()
    return v.real

def evaluate(j):
    q=arb(j)/10
    s=(1-q*q).sqrt(); h=1+s
    t=q.asin(); L=(s/(t/2).cos()).log()
    I=t*integrate(lambda x,a:((t*x).cos()/(t*x/2).cos()).log(analytic=a))
    R=4*s**8-4*s**7-12*s**6+13*s**5+13*s**4-18*s**3-s**2+4*s+4
    P=1080*s**5-1620*s**4-3228*s**3+848*s**2+1501*s-9
    E=R/(64*h*q**8)-s*(s-1)**2*(s+3)*t/(32*h*q**9)+s*(5-2*s*s)*L/(32*q**10)-3*I/(32*q**11)
    D=P/(6720*h*q**4)+(16*s**4-12*s**2+1)*t/(40*q**5)+(16*s**5-20*s**3+5*s)*L/(20*q**6)
    def term(z,analytic):
        g=h+acb(0,q)*z
        u=h+s*g; v=h-s*g
        Z=-(g*g+g+1)/(4*g**3)+1/(8*h*g)+(g+1)**2/(8*u*g**2)
        Z+= (h/(s*g)).log(analytic=analytic)/(4*v**3)-1/(2*u*v**2)
        return Z,1/g**3
    def density(z,analytic):
        a,b=term(z,analytic); c,d=term(-z,analytic)
        # Holomorphic polarization: no conjugation on the integration discs.
        return (a+c)*(b+d)/4 if k==0 else -(a-c)*(b-d)/4
    for k in (0,1):
        entropy=64*arb.pi()*h/s*(E+(-1)**k*D)/2
        wald=-256*arb.pi()*h*integrate(density)
        area=4*(entropy-wald)
        yield area,entropy,wald

def half(x):return arb(1)/(2*10**len(x.split('.')[1]))
def flag(delta,h):
    if abs(delta)>h:return 1
    assert abs(delta)<h
    return 0
def run():
    output=Path(__file__).parent/'results'
    output.mkdir(exist_ok=True)
    stats=[0,0,0]
    with (output/'published.csv').open('w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow('q sector A_published S_published A_ball S_ball W_ball deltaA deltaS deltaW binA binS binW outA outS outW'.split())
        for j in range(1,10):
            for k,vals in enumerate(evaluate(j)):
                a,b=A[k].split()[j-1],S[k].split()[j-1]
                err=[arb(a)-vals[0],arb(b)-vals[1],arb(b)-arb(a)/4-vals[2]]
                tol=[half(a),half(b),half(b)+half(a)/4]
                flags=[flag(u,v) for u,v in zip(err,tol)]
                assert max(t.rad() for t in vals)<arb('1e-24'),vals
                nums=[t.str(24) for t in list(vals)+err+tol]
                w.writerow([f'0.{j}',('GB','CS')[k],a,b,*nums,*flags])
                stats=[x+y for x,y in zip(stats,flags)]
                if any(flags):print(j,k,nums[:3],flags,flush=True)
    print(stats)
    assert stats==[2,2,0]
if __name__=='__main__':run()
