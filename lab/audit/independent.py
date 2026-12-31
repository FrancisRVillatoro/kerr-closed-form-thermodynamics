"""Symbolic challenges independent of the metric, scalar and quadrature codes."""
import sympy as sy
from pathlib import Path
import csv
x,s,R=sy.symbols('x s R',real=True)
w=1-x*x
def zero(expr):
    if sy.cancel(sy.expand(expr))!=0:
        raise ArithmeticError(str(expr))

# Interpolants: use exact polynomial remainders for every basis vector.
for l in (1,2,3,6,9,14,19,22,24):
    T=sy.chebyshevt(2*l,x)
    for k in range(l):
        g=w*x**(2*k+1)
        p=sy.rem(g,T,x)
        zero(g-p+p.subs(x,1)*x*T)
    # First/second derivative norms follow from the positive Chebyshev expansion.
    zero((x*T).diff(x).subs(x,1)-(4*l*l+1))
    zero((x*T).diff(x,2).subs(x,1)-sy.Rational(4,3)*l*l*(4*l*l+5))
    # Counterexample to regularity from odd parity alone.
    zero(sy.limit((1-x)*4*x*x/w,x,1)-2)
print("exact interpolation and end derivatives, 9 spaces: OK")

C,B,D=sy.symbols("C B D")
z=sy.Function('z')(x)
a=sy.Function('a')(x)
A=C-2*x/w
def lap(y):
    return w*y.diff(x,2)-2*x*y.diff(x)
zero((lap(w*z)-(w*A**2+B)*w*z)/w-(lap(z)-4*x*z.diff(x)+(-2-w*C**2+4*x*C-B)*z))
zero(((w*z).diff(x)+A*w*z)-(w*z.diff(x)+(w*C-4*x)*z))
zero((w*a.diff(x)-2*x*a-w*A*a)/w-(a.diff(x)-C*a))
print("three regularized operator identities: OK")

# Orbit divergence identity for a harmonic density rho, independent jet of beta.
u,t=sy.symbols("u t")
rho=sy.sinh(u)*sy.sin(t)
v=sy.Matrix([sy.Function("b"+str(i))(u,t) for i in [0,1]])
coord=[u,t]
dr=sy.Matrix([rho.diff(k) for k in coord])
E=-(dr*v.T+v*dr.T-sy.eye(2)*dr.dot(v))
for i in [0,1]:
    zero(sum(E[i,j].diff(coord[j])+dr[i]*v[j].diff(coord[j])+
             dr[j]*(v[i].diff(coord[j])-v[j].diff(coord[i])) for j in [0,1]))
print("Bianchi divergence and orientation: OK")

# Verify D_s,xx by differentiating the regular part of the quadratic primitive.
m,b,t=sy.symbols('m b t')
H=(m+s+b*(2*t-1))*(R-s)+(2*s+(m-s+b)*t)*(m+s+b*((1+x)*t-1))
a0,a1,a2=[sy.expand(H).coeff(t,j) for j in range(3)]
A0=m*m-b*b
at0=lambda f:sy.factor(f.subs({R:0,s:0}))
Ps=at0(sy.diff(a1*a1-4*a0*a2,s)/(2*A0))
zero(Ps)
dh=at0(2*((2*a0+a1).diff(s)+Ps)/(2*a0+a1+A0)-1/(m+s-b)-H.diff(s).subs(t,1)/H.subs(t,1))
U=sy.factor(dh/A0)
Ds=-((2*U.diff(m,2)+b*U.diff(m,2,b))/4).subs({m:1,b:sy.I})
zero(Ds.diff(x,2))
print("scalar generator, partial_s D at corner:",sy.simplify(Ds))
r=sy.symbols('r',positive=True)
zero((-sy.diff(2*(sy.sqrt(1+r*r)-r),r,3)/4).subs(r,1)-3*sy.sqrt(2)/16)
print("next logarithmic projection: OK")

# Re-read printed strings as exact rationals. A ball radius is included as
# a rational upper bound and never dropped near an endpoint.
base=Path(__file__).resolve().parents[1]
def centre_radius(s):
    left,right=s.strip('[]').split(' +/- ')
    return sy.Rational(left),sy.Rational(right)
def printed(s):
    return sy.Rational(s),sy.Rational(1,2*10**len(s.split('.')[1]))
def outside(a,b):
    v,r=a
    x,t=b
    if abs(v-x)>t+r:
        return 1
    if abs(v-x)+r<t:
        return 0
    raise ArithmeticError("unresolved")
count=[0,0,0]
with (base/'axis/results/balls.csv').open() as f:
    records=list(csv.DictReader(f))
assert len(records)==18
for row in records:
    A,e=printed(row['A_print'])
    S,d=printed(row['S_print'])
    for j,(key,interval) in enumerate(zip(('A','S','W'),((A,e),(S,d),(S-A/4,d+e/4)))):
        v=outside(centre_radius(row[key]),interval)
        assert v==int(row['outside_'+key])
        count[j]+=v
        if v:
            print(row['q'],row['sector'],key,"outside")
assert count==[2,2,0]
print("independent rational comparison of 54 printed intervals:",count)
