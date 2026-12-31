"""Independent checks of the static and linear-in-spin metric, m=1.

Run with Python 3 and SymPy. No other local files or data are required.
All arithmetic is exact. The time and azimuth coordinates are nonrotating at
infinity; x=cos(theta), epsilon_{t r x phi} > 0. No first-law input enters the
radial solutions. The final comparisons use separate scalar energy integrals.
"""
import functools
import itertools

import sympy as sp

t,r,x,az,a,z = sp.symbols("t r x phi a z", real=True)
X = (t,r,x,az)
w = 1-x*x
D4 = range(4)
cache = functools.lru_cache(maxsize=None)


def check(left, right=0):
    difference = sp.factor(left-right)
    if difference != 0:
        raise ArithmeticError(str(difference))


def lin(expr):
    """Truncate a polynomial to its zeroth and first spin coefficients."""
    expanded = sp.expand(expr)
    return sp.factor(expanded.coeff(a,0)) + a*sp.factor(expanded.coeff(a,1))


def metric(n, b, om):
    """Independent areal metric and inverse through linear spin."""
    g = sp.diag(-b*b*n, 1/n, r*r/w, r*r*w)
    g[0,3] = g[3,0] = -a*r*r*w*om
    inv = sp.diag(-1/(b*b*n), n, w/r**2, 1/(r*r*w))
    inv[0,3] = inv[3,0] = -a*om/(b*b*n)
    for i,j in itertools.product(D4,repeat=2):
        check(lin((g*inv)[i,j]), int(i==j))

    @cache
    def christ(i,j,k):
        return lin(sum(inv[i,l]*(g[l,j].diff(X[k])+g[l,k].diff(X[j])
                                -g[j,k].diff(X[l]))/2 for l in D4))

    @cache
    def riem(i,j,k,l):
        return lin(christ(i,l,j).diff(X[k])-christ(i,k,j).diff(X[l])
                   +sum(christ(i,k,m)*christ(m,l,j)-christ(i,l,m)*christ(m,k,j)
                        for m in D4))

    @cache
    def ric(i,j):
        return lin(sum(riem(k,i,k,j) for k in D4))

    @cache
    def mixed(i,j):
        return lin(sum(inv[i,k]*ric(k,j) for k in D4))

    return g,inv,christ,riem,mixed


def metric_lhs():
    """Check all geometric left sides of the areal equations."""
    n,b,om = (sp.Function(label)(r) for label in ('N','B','W'))
    *_,ric = metric(n,b,om)
    gt = ric(0,0)-sum(ric(i,i) for i in D4)/2
    check(gt, (n+r*n.diff(r)-1)/r**2)
    check(ric(1,1)-ric(0,0), 2*n*b.diff(r)/(r*b))
    check(ric(0,3), -a*w*(r**4*om.diff(r)/b).diff(r)/(2*r**2*b))
    print("Areal metric equations: G^t_t, G^r_r-G^t_t, G^t_phi verified.")


f = 1-2/r
p = -1/(8*r)-1/(8*r**2)-1/(6*r**3)
d = 5/(32*r**2)+5/(16*r**3)+9/(16*r**4)


def sources():
    """Construct both sources from Kerr curvature and scalar Hessians."""
    g,inv,christ,riem,ric = metric(f,sp.Integer(1),2/r**3)
    for i,j in itertools.product(D4,repeat=2):
        check(ric(i,j))

    @cache
    def weyl(i,j,k,l):
        return lin(sum(g[i,m]*riem(m,j,k,l) for m in D4 if g[i,m]!=0))

    @cache
    def dual(i,j,k,l):
        # The undifferentiated orientation factor is sqrt(-g) = r^2 + O(a^2).
        return lin(sum(r**2*sp.LeviCivita(i,j,h,b)*inv[h,m]*inv[b,n]*weyl(m,n,k,l)/2
                       for h,b in itertools.permutations(D4,2) if len({i,j,h,b})==4
                       for m,n in itertools.product(D4,repeat=2) if inv[h,m]*inv[b,n]!=0))

    def channel(field, curvature, sign):
        @cache
        def hessian(i,j):
            return lin(field.diff(X[i],X[j]) - sum(christ(k,i,j)*field.diff(X[k]) for k in D4))

        @cache
        def raised(i,j):
            return lin(sum(inv[i,m]*inv[j,n]*hessian(m,n)
                           for m,n in itertools.product(D4,repeat=2) if inv[i,m]*inv[j,n]!=0))

        @cache
        def y(i,j):
            return lin(sign*sum(curvature(i,m,j,n)*raised(m,n)
                                for m,n in itertools.product(D4,repeat=2) if raised(m,n)!=0))

        def T(i,j):
            # Mixed source in the Einstein equation, not the Ricci equation.
            grad2 = sum(inv[m,n]*field.diff(X[m])*field.diff(X[n])
                        for m,n in itertools.product(D4,repeat=2))
            return lin(sum(inv[i,k]*(y(k,j)+2*field.diff(X[k])*field.diff(X[j]))
                           for k in D4 if inv[i,k]!=0)-int(i==j)*grad2)

        return T(0,0),T(1,1),sp.factor(T(0,3)/(a*w))

    check((r**2*f*p.diff(r)).diff(r),3/r**4)
    check((r**2*f*d.diff(r)).diff(r)-2*d,-18/r**5)
    Tt,Tr,Hg = channel(p,weyl,1)
    ct,cr,Hc = channel(a*x*d,dual,-1)
    check(ct)
    check(cr)
    check(Hg,9*(r**3-16)/(8*r**9))
    check(Hc,15*(3*r**2+8*r+18)/(32*r**8))
    print("Kerr sources H_GB =", Hg, " H_CS =", Hc)
    return Tt,Tr,Hg,Hc


def tail(expr):
    """Integral from r to infinity for a sum of inverse powers."""
    prim = sp.integrate(sp.expand(sp.cancel(expr)),r)
    check(sp.limit(prim,r,sp.oo))
    return -prim


def at_horizon(expr):
    return sp.factor(expr.subs(r,2))


def main():
    metric_lhs()
    Tt,Tr,Hg,Hc = sources()
    mass = tail(r**2*Tt/2)
    lapse = -tail(r*(Tr-Tt)/(2*f))
    mh = at_horizon(mass)
    K = at_horizon(lapse-2*mass.diff(r)-mass)
    area = 8*mh
    check(mh,-sp.Rational(49,5120))
    check(area,-sp.Rational(49,640))
    check(K,sp.Rational(73,7680))
    print("Mass profile =",sp.factor(mass), "\nLog lapse =", sp.factor(lapse))
    print("A_2/(4 pi) =",area," K =",K)

    rz = (1+z)**2/(2*z)
    b_integral = sp.factor(((mass-mh)/(r-2)).subs(r,rz)/z)
    mu = -mh+sp.integrate(b_integral,(z,0,1))
    e_integral = sp.factor((r**2*f*p.diff(r,2)/r**3).subs(r,rz)*(1-z*z)/(2*z))
    eplus = sp.integrate(e_integral,(z,0,1))
    check(mu, sp.Rational(1117,147840))
    check(eplus,-sp.Rational(41,19712))
    print("Seed mass =",mu," e_+ =",eplus)

    # Scalar energy at zero spin and both coefficients of a^2. The moving
    # lower endpoint h=2-a^2/2 contributes the last term in E_g2.
    E0 = at_horizon(tail(-6*p/r**4))
    E_g2 = at_horizon(tail(80*p/r**6-2*p.diff(r)**2)-3*p/8)
    E_c2 = at_horizon(tail(12*d/r**5))
    Wald = -at_horizon(p)
    check(K,E0/2)
    check(area,2*E0-Wald)
    check(mu,eplus+Wald/4-E0)
    print("Static E =",E0," W =",Wald)

    for label,H,l,m0,E2 in (("GB",Hg,lapse,mh,E_g2),("CS",Hc,sp.S.Zero,sp.S.Zero,E_c2)):
        shift = -tail((2*tail(r**2*H)-6*l)/r**4)
        check((r**4*shift.diff(r)+6*l).diff(r),-2*r**2*H)
        omegah = at_horizon(shift)-3*m0/4
        check(omegah,-E2/2)
        print(label,"shift =",sp.factor(shift))
        print(label,"Omega_2/a =",omegah," [a^2]E =",E2)

    print("Exact static and linear-spin checks passed.")


if __name__ == '__main__':
    main()
