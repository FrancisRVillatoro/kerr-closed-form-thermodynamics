"""Independent rational enclosures for Paper I.1C at q = 3/5.

Only the Python standard library is needed. The Galerkin side uses
the differential equation, with a rigorous source truncation and
residual bound. The formula side uses elementary series with explicit
remainders for all transcendental terms. No shared integration kernel.
"""
from fractions import Fraction as R
from math import comb, factorial, prod

q, s = R(3, 5), R(4, 5)
h, z = 1+s, q/(1+s)
K, MAXL, NR = 64, 21, 21


def angular(k, ell):
    # Coefficient of ordinary P_ell in x**k.
    return R((2*ell+1)*factorial(k),
             prod(range(k-ell, 0, -2))*prod(range(k+ell+1, 0, -2)))


def b(k):
    # Coefficient of x**k in (1+x)/(1-x)**5.
    return comb(k+4, 4)+comb(k+3, 4)


def solve(a, rhs):
    # Exact Gaussian elimination on a positive definite rational matrix.
    n = len(rhs)
    m = [row+[x] for row, x in zip(a, rhs)]
    for j in range(n):
        assert m[j][j] > 0
        for i in range(j+1, n):
            scale = m[i][j]/m[j][j]
            for k in range(j+1, n+1):
                m[i][k] -= scale*m[j][k]
    x = [R(0)]*n
    for i in reversed(range(n)):
        x[i] = (m[i][n]-sum(m[i][j]*x[j] for j in range(i+1, n)))/m[i][i]
    return x


def galerkin(parity):
    # The radial variable T = h/r lies in (0,1] and dr = -h/T**2 dT.
    # Radial polynomials with zero constant term are in the energy domain.
    # For even degrees, the source is real. For odd degrees, keep Im F.
    idx = range(1, NR+1)
    lower = R(0)
    residual = R(0)
    for ell in range(parity, K+1, 2):
        ll = ell*(ell+1)
        f = {k+4: 3*(-1)**((k+parity)//2)*b(k)*z**k*angular(k, ell)/h**4
             for k in range(ell, K+1, 2)}
        weight = R(2, 2*ell+1)
        res = dict(f)
        if ell <= MAXL:
            # Integral of T**i A_ell(T**j) in dr.
            a = [[h*(R(ll+i*j, i+j-1)-R(2*i*j, i+j)/h
                     + z**2*R(i*j, i+j+1)) for j in idx] for i in idx]
            rhs = [h*sum(c/(j+i-1) for i, c in f.items()) for j in idx]
            coef = solve(a,rhs)
            lower += weight*sum(x*y for x,y in zip(rhs,coef))
            # Direct application of A = -div Delta grad + ell(ell+1).
            for i, c in enumerate(coef, 1):
                for j, p in enumerate([ll-i*(i-1), 2*i*i/h, -i*(i+1)*z*z]):
                    res[i+j] = res.get(i+j,R(0))-p*c
            # Verify Galerkin orthogonality also from the strong residual.
            assert all(sum(c/(i+j-1) for i,c in res.items())==0 for j in idx)
        residual += weight*h*sum(c*d/(i+j-1) for i,c in res.items()
                                 for j,d in res.items())
    # For k>K the absolute coefficient ratios are at most z*(K+5)/(K+1).
    # All radial powers here have L2 norm (including angle) <= sqrt(2h/7)<1.
    assert 2*h < 7
    ratio = z*R(K+5,K+1)
    assert ratio < 1 and residual >= 0
    tail = 3*b(K+1)*z**(K+1)/(h**4*(1-ratio))
    norm = 3*(1+z)/(h**4*(1-z)**5)
    delta = 4*tail*(2*norm+tail)
    # A^{-1} <= 4 by radial Hardy. For truncated source FK, the energy
    # defect equals <FK-Au,A^{-1}(FK-Au)> for this exact Galerkin solve.
    return lower-delta, lower+4*residual+delta


def evaluate(theta,logarithm,integral):
    r = 4*s**8-4*s**7-12*s**6+13*s**5+13*s**4-18*s**3-s**2+4*s+4
    p = 1080*s**5-1620*s**4-3228*s**3+848*s**2+1501*s-9
    energy = (r/(64*h*q**8)-s*(s-1)**2*(s+3)*theta/(32*h*q**9)
              +s*(5-2*s*s)*logarithm/(32*q**10)-3*integral/(32*q**11))
    difference = (p/(6720*h*q**4)+(16*s**4-12*s**2+1)*theta/(40*q**5)
                  +(16*s**5-20*s**3+5*s)*logarithm/(20*q**6))
    return (energy+difference)/2, (energy-difference)/2


def elementary_enclosure(parity, n=44):
    # theta = 2 atan z, L = log(1-z**2)-log(1+z**2)/2.
    # u = tan(t/2) gives I = 2*int_0^z L(u)/(1+u**2) du.
    # Absolute log coefficients are <=3/2, those for L/(1+u**2)
    # at degree 2j are <=3j/2. All three remainders after degree index n
    # are bounded by 2*(z**2)**(n+1)/(1-z**2) at this z.
    theta, logarithm, integral, g = 2*z, R(0), R(0), R(0)
    for j in range(1,n+1):
        a = R((-1)**j-2,2*j)
        g = a-g
        theta += 2*z*(-z*z)**j/(2*j+1)
        logarithm += a*z**(2*j)
        integral += 2*z*g*z**(2*j)/(2*j+1)
    eps = 2*z**(2*n+2)/(1-z*z)
    vals = [evaluate(theta+i*eps,logarithm+j*eps,integral+k*eps)[parity]
            for i in (-1,1) for j in (-1,1) for k in (-1,1)]
    return min(vals),max(vals)


def bracket(lo,hi,n):
    # Outward rounding to a decimal grid, performed with integers.
    x, y = (lo*10**n)//1, -((-hi*10**n)//1)
    assert 0 < x <= y < 10**n
    return f'[0.{x:0{n}d}, 0.{y:0{n}d}]'


if __name__ == '__main__':
    print(f'q={q}, s={s}, source degree {K}, Legendre degrees 0..{MAXL}, radial degree {NR}')
    for parity, name in enumerate(['GB','CS']):
        lo,hi = galerkin(parity)
        flo,fhi = elementary_enclosure(parity)
        print(name, 'PDE', bracket(lo,hi,28), 'width', bracket(hi-lo,hi-lo,25))
        print(name, 'formula', bracket(flo,fhi,28))
        assert lo < flo < fhi < hi
        assert hi-lo < R(1,10**23)
    print("Both independently enclosed closed-form values lie inside the PDE bounds.")
