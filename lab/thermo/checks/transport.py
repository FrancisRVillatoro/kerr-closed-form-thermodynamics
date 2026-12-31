"""Exact check of the tangential reduction for arbitrary 0 < s < 1.
Usage: python transport.py. Requires SymPy. No data files or numerical fits.

Rather than expanding dilogarithms, differentiate the endpoint one-form
dN = sum_i sigma_i log(z_i) dlog(r_i), N = W*J/2. All mixed derivatives
are taken in the four independent variables (m,n,u,v), with s fixed.
"""
from functools import cache
from itertools import product
from math import comb, prod
import sympy as sp
from sympy.polys.fields import field


def check_zero(value):
    if sp.cancel(value) != 0:
        raise ArithmeticError(str(value))


# First certify the differential identities before physical specialization.
a, c, d, e, b, t, tau, y = sp.symbols("A C D E b t tau y")
ell, h = a + (c-a)*t, b + (c-b)*t
beta = h*(ell-a)/(e-d)
H = ell*y + h*(a + (ell-a)*tau)
Q = y + d + (e-d)*tau
check_zero(H.diff(tau)/(e-d)-beta*H.diff(y)/ell)
check_zero(Q.diff(tau)/(e-d)-beta*Q.diff(y)/ell-1+beta/ell)
# Integrate the tangential identity on [0,1] x [0,infinity).
# The lower radial edge contains log(z_minus/z_plus). Resolve it
# into (h*A-ell*D)*I_minus - (h*ell-ell*E)*I_plus.
check_zero(h*a-beta*d-beta*(h*a-ell*d)/ell-h*a*(1-beta/ell))
check_zero(h*a-beta*d-beta*(h*ell-ell*e)/ell-h*ell*(1-beta/ell))
M, K = a*e*(c-b)-d*c*(a-b), (c-a)*d*e
zm, zp = h*a/(ell*d), h/e
check_zero(zm.diff(t)/(M-K*zm)-a/(ell*d*(a*e-ell*d)))
check_zero(zp.diff(t)/(M-K*zp)-1/(e*(a*e-ell*d)))
endpoints = [a/d, b/d, c/e, b/e]
signs = [1, -1, -1, 1]
if [sp.cancel(z.subs(t,T)) for z in [zm,zp] for T in (1,0)] != endpoints:
    raise ArithmeticError("Endpoint mismatch")
pole = M/K
check_zero(prod(((z-pole)/z)**sign for z,sign in zip(endpoints,signs))-1)
P,Z = sp.symbols("P Z")
primitive = -sp.log(Z)/(Z-P) + sp.log((Z-P)/Z)/P
check_zero(primitive.diff(Z)-sp.log(Z)/(Z-P)**2)
check_zero((K-M)/((Z-1)*(M-K*Z))-1/(Z-pole)+1/(Z-1))
print("Transport, changes of variables, partial fractions and log cancellation: exact.")

# Factorizations of r_i=(z_i-p)/(z_i-1) and z_i. No branch choices
# are made when computing logarithmic derivatives of the factors.
m,n,u,v = coords = sp.symbols("m n u v")
A,C,D,E = m+b/2-u, m+b/2+u, n+b/2-v, n+b/2+v
subst = {a:A,c:C,d:D,e:E}
W = (K-M).subs(subst).expand()
factors = [
    [(a-b,d*c-a*e),(c-a,e,a-d)],
    [(c,a-b,d-e),(c-a,e,b-d)],
    [(c-b,d*c-a*e),(c-a,d,c-e)],
    [(a,c-b,d-e),(c-a,d,b-e)]]
for z,(top,bot) in zip(endpoints,factors):
    check_zero(prod(top)/prod(bot)-(z-pole)/(z-1))
z_factors = [[(a,),(d,)], [(b,),(d,)], [(c,),(e,)], [(b,),(e,)]]

# Rational field at the evaluation point. Physical s=(x+1/x)/2,
# u=U=iq=(1/x-x)/2, v=-U. x is exp(-i*theta).
F,x = field("x", sp.QQ)
O, I = F.zero, F.one
s, U = (x+1/x)/2, (1/x-x)/2
physical = (I,I,U,-U,2*s)
zero = (0,0,0,0)
total = (2,2,1,1)


@cache
def parts(alpha):
    return tuple(product(*(range(k+1) for k in alpha)))


def sub(alpha,beta):
    return tuple(a-b for a,b in zip(alpha,beta))


def lower(alpha,i):
    v = list(alpha)
    v[i] -= 1
    return tuple(v)


def multi_binomial(alpha,beta):
    return prod(comb(a,b) for a,b in zip(alpha,beta))


@cache
def derivative(g,alpha):
    # Evaluate an ordinary mixed derivative of a polynomial over Q.
    poly = g
    for var,order in zip(coords,alpha):
        if order:
            poly = sp.diff(poly,var,order)
    return sum((F.from_expr(coeff)*prod(r**k for r,k in zip(physical,powers))
                for powers,coeff in sp.Poly(poly,*coords,b).terms()),O)


@cache
def log_derivative(g,alpha):
    # D_i g = g * D_i log(g), followed by D^(alpha-e_i).
    gamma = lower(alpha,next(i for i,k in enumerate(alpha) if k))
    value = derivative(g,alpha)
    for beta in parts(gamma):
        if beta != zero:
            value -= (multi_binomial(gamma,beta)*derivative(g,beta)
                      *log_derivative(g,sub(alpha,beta)))
    return value / derivative(g,zero)


@cache
def dlog(family,index,alpha):
    top,bot = (factors if family=="r" else z_factors)[index]
    return (sum(log_derivative(g.subs(subst),alpha) for g in top)
            -sum(log_derivative(g.subs(subst),alpha) for g in bot))


# At the center z=(x,d0*x,1/x,d0) and r=(1/x,1/x^2,x,x^2).
d0 = 2*s/(1+x)
for sets,expected in [(z_factors,[x,d0*x,1/x,d0]), (factors,[1/x,1/x**2,x,x**2])]:
    for (top,bot),exp in zip(sets,expected):
        result = prod(derivative(g.subs(subst),zero) for g in top)
        result /= prod(derivative(g.subs(subst),zero) for g in bot)
        if result != exp:
            raise ArithmeticError("Endpoint specialization")
if derivative(W,zero) != -8*U**3:
    raise ArithmeticError("W mismatch")
print("Physical endpoints, logarithmic ratios and prefactor: exact.")


# Every component is the coefficient of [1, log(x), log(d0), N_center].
logs = [(1,0),(1,1),(-1,0),(0,1)]


def numerator_derivative(alpha,i):
    if alpha == zero:
        return [O,O,O,I]
    gamma = lower(alpha,i)
    result = [O,O,O,O]
    for j,sign in enumerate(signs):
        term = sign*dlog("r",j,alpha)
        result[1] += term*logs[j][0]
        result[2] += term*logs[j][1]
        for beta in parts(gamma):
            if beta != zero:
                result[0] += (sign*multi_binomial(gamma,beta)
                              *dlog("z",j,beta)*dlog("r",j,sub(alpha,beta)))
    return result


@cache
def pairing_derivative(alpha):
    # Recursively differentiate W*J=2*N in the four independent variables.
    choices = [i for i,k in enumerate(alpha) if k] or [None]
    target = numerator_derivative(alpha,choices[0])
    for i in choices[1:]:
        if target != numerator_derivative(alpha,i):
            raise ArithmeticError("Mixed derivative disagreement")
    result = [2*r for r in target]
    for beta in parts(alpha):
        if beta != zero:
            scale = multi_binomial(alpha,beta)*derivative(W,beta)
            if scale:
                other = pairing_derivative(sub(alpha,beta))
                result = [r-scale*v for r,v in zip(result,other)]
    return [r/derivative(W,zero) for r in result]


result = [O,O,O,O]
for i,j in product(range(2),repeat=2):
    # (1/2+u/4*d_u)(1/2+v/4*d_v) d_m^2 d_n^2.
    weight = (U**i)*((-U)**j)/2**(2+i+j)
    deriv = pairing_derivative((2,2,i,j))
    result = [r+weight*value for r,value in zip(result,deriv)]
rational,log_x,log_d,central = result
poly = 4*s**8-4*s**7-12*s**6+13*s**5+13*s**4-18*s**3-s**2+4*s+4
for name,found,expected in [
    ("fraction",rational,poly/(64*(1+s)*U**8)),
    ("angle",log_x-log_d/2,s*(s-1)**2*(s+3)/(32*(1+s)*U**9)),
    ("log",log_d,s*(2*s**2-5)/(32*U**10)),
    ("integral",central,-3/(128*U**11))]:
    if found != expected:
        raise ArithmeticError(f"Mismatch in {name}")
    print(f"{name}: exact")
print("All 36 mixed derivatives satisfy the recurrence and every index order agrees.")
