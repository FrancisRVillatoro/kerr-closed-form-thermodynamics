"""Coincident-sign energy at arbitrary spin by subtraction at an apparent pole.
Usage: python parity.py. Requires SymPy only. All algebra is over Q(x).
Coefficients of a function are its unnormalized mixed partial derivatives
in (m,n,u,v), evaluated *after* taking the derivatives, at (1,1,U,U).
Complex logarithms enter only through log(x) and L=log(s/cos(theta/2)).
"""
from itertools import product
from math import comb, prod
import sympy as sp
from sympy.polys.fields import field

F,x = field("x", sp.QQ)
O, I = F.zero, F.one
s, U = (x+1/x)/2, (1/x-x)/2
b = 2*s
zero = (0,0,0,0)
total = (2,2,1,1)
indices = list(product(*(range(k+1) for k in total)))
degree = sum(total)
complement = {a: [(j,tuple(ai-ji for ai,ji in zip(a,j)),
                   prod(comb(ai,ji) for ai,ji in zip(a,j)))
                  for j in product(*(range(k+1) for k in a))] for a in indices}


def constant(c):
    return {zero:c}


def add(*args):
    out = {}
    for arg in args:
        for index,value in arg.items():
            out[index] = out.get(index,O)+value
    return {index:value for index,value in out.items() if value}


def scale(g,k):
    return {a:k*val for a,val in g.items()} if k else {}


def minus(g,h):
    return add(g,scale(h,-1))


def multiply(g,h):
    result = {}
    for a in indices:
        value = sum((weight*g[j]*h[k] for j,k,weight in complement[a]
                     if j in g and k in h),O)
        if value:
            result[a] = value
    return result


def divide(g,h):
    result = {}
    for a in indices:
        value = g.get(a,O)-sum((weight*h[j]*result[k] for j,k,weight in complement[a]
                            if j != zero and j in h and k in result),O)
        if value:
            result[a] = value/h[zero]
    return result


def log_change(g):
    # All positive-order derivatives of log(g) from g * d log(g) = d g.
    result = {}
    for a in indices[1:]:
        unit = tuple(int(j==next(i for i,k in enumerate(a) if k)) for j in range(4))
        gamma = tuple(ai-ui for ai,ui in zip(a,unit))
        value = g.get(a,O)
        for j,k,weight in complement[gamma]:
            if j != zero and j in g:
                alpha = tuple(ki+ui for ki,ui in zip(k,unit))
                value -= weight*g[j]*result.get(alpha,O)
        if value:
            result[a] = value/g[zero]
    return result


def linear(center,dm,dn,du,dv):
    result = constant(center)
    for i,coeff in enumerate([dm,dn,du,dv]):
        if coeff:
            result[tuple(int(j==i) for j in range(4))] = coeff*I
    return result


A = linear(1+x,1,0,-1,0)
C = linear(1+1/x,1,0,1,0)
D = linear(1+x,0,1,0,-1)
E = linear(1+1/x,0,1,0,1)
K = multiply(minus(C,A),multiply(D,E))
M = minus(multiply(multiply(A,E),minus(C,constant(b))),
          multiply(multiply(D,C),minus(A,constant(b))))
w = divide(minus(K,M),K)   # 1-p
if zero in w:
    raise ArithmeticError("Expected p=1 at coincidence")
powers = [constant(I)]
for k in range(degree):
    powers.append(multiply(powers[-1],w))


def upper(g,h):
    # G(z,p)=integral_0^1 log(1+(z-1)t)/(1+(p-1)t) dt, with z(0)=1.
    delta = divide(minus(g,h),h)
    if zero in delta:
        raise ArithmeticError("Expected z=1 at upper endpoint")
    dpow = constant(I)
    result = {}
    for n in range(1,degree+1):
        dpow = multiply(dpow,delta)
        for k in range(degree-n+1):
            result = add(result,scale(multiply(powers[k],dpow),
                                      (-1)**(n-1)*I/(n*(n+k+1))))
    return result


def lower(h):
    # z=b/h. Return coefficients of 1 and log(z_center).
    delta = divide(minus(constant(b),h),h)
    log = scale(log_change(h),-1)
    # I_0=log(z)/(z-1), I_j=(1/j-I_{j-1})/(z-1).
    rational,weight = divide(log,delta),divide(constant(I),delta)
    out1,out2 = {},{}
    for k in range(degree+1):
        # g_k(z)=integral_0^1 t^k log(1+(z-1)t) dt
        #       =(log(z)-1/(k+1)+I_k)/(k+1).
        val = add(log,constant(-I/(k+1)),rational)
        coeff = add(constant(I),weight)
        out1 = add(out1,scale(multiply(powers[k],val),I/(k+1)))
        out2 = add(out2,scale(multiply(powers[k],coeff),I/(k+1)))
        if k<degree:
            rational = divide(minus(constant(I/(k+1)),rational),delta)
            weight = divide(scale(weight,-1),delta)
    return out1,out2


def contract(g):
    pair = divide(scale(g,2),K)
    return sum((U**(i+j)*pair.get((2,2,i,j),O)/2**(2+i+j)
                for i,j in product(range(2),repeat=2)),O)


loD,wtD = lower(D)
loE,wtE = lower(E)
Fp = add(*(scale(power,I/(k+1)) for k,power in enumerate(powers)))
# Exact regularized formula J=2/K*(sum sigma_i G(z_i,p) - F(p)*log(A/C)).
rational = contract(add(upper(A,D),scale(upper(C,E),-1),loE,scale(loD,-1),
                        multiply(Fp,minus(log_change(C),log_change(A)))))
logx = contract(add(scale(wtE,I/2),scale(wtD,I/2),scale(Fp,-1)))
logL = contract(minus(wtE,wtD))
P = 1080*s**5-1620*s**4-3228*s**3+848*s**2+1501*s-9
Q = 16*s**4-12*s**2+1
R = 16*s**5-20*s**3+5*s
for name,res,expected in [
    ('rational',rational,P/(6720*(1+s)*U**4)),
    ('log(x)',logx,-Q/(40*U**5)),
    ('L',logL,-R/(20*U**6))]:
    if res != expected:
        raise ArithmeticError(f"Mismatch in {name}")
    print(f"{name}: exact")

# Certify the subtraction at the apparent pole, including its sign.
a,c,d,e,b,t,z,p,r = sp.symbols("A C D E b t z p r")
ell = a+(c-a)*t
h = b+(c-b)*t
zm,zp = h*a/(ell*d),h/e
pole = (a*e*(c-b)-d*c*(a-b))/((c-a)*d*e)
for diff in [
    (pole-zm)/(pole-zp)-c*(a-b)/((c-b)*ell),
    zm.diff(t)/(pole-zm)-zp.diff(t)/(pole-zp)-ell.diff(t)/ell,
    (1/(1+(z-1)*r)-1/(1+(p-1)*r))/(p-z)
       -sp.log(1+(z-1)*r).diff(z)/(1+(p-1)*r)]:
    if sp.cancel(diff) != 0:
        raise ArithmeticError("Pole subtraction mismatch")
print("Cancellation of the pole and primitive: exact.")

# Check finite limits and the first few terms, without small-angle cancellation.
q = sp.symbols("q", positive=True)
a = sp.sqrt(1-q**2)
poly = 1080*a**5-1620*a**4-3228*a**3+848*a**2+1501*a-9
qpoly = 16*a**4-12*a**2+1
rpoly = 16*a**5-20*a**3+5*a
L = sp.log(1-q*q)/2 - sp.log((1+a)/2)/2
energy = (poly/(6720*(1+a)*q**4)+qpoly*sp.asin(q)/(40*q**5)
          +rpoly*L/(20*q**6))
small = sp.series(energy,q,0,10)
if small.removeO().subs(q,0) != sp.Rational(73,3840):
    raise ArithmeticError("Static limit mismatch")
print("Small-spin series:",small)
ext = (poly.subs(q,1)/6720+qpoly.subs(q,1)*sp.pi/80)
if ext != sp.pi/80-sp.Rational(3,2240) or rpoly.subs(q,1) != 0:
    raise ArithmeticError("Extremal limit mismatch")
print("Extremal limit:",ext)
