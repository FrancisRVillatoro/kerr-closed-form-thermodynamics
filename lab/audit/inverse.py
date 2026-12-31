"""I.1B. Exact algebra for the continuous inverse, followed by numerical probes.

Run with Python 3, SymPy and NumPy. No data files or collocation solver are used.
See the manuscript, Appendix D, for the analytical comparison.
"""
import numpy as np
import sympy as sp


def zero(expr):
    residual = sp.factor(expr)
    assert residual == 0, residual


def exact_kerr():
    r, x, a = sp.symbols("r x a", real=True)
    delta, w = r**2 - 2*r + a**2, 1-x**2
    sigma = r**2 + a**2*x**2
    n = (r**2+a**2)**2 - a**2*delta*w
    X, om = w*n/sigma, 2*a*r/n
    ar, ax = X.diff(r)/X, X.diff(x)/X
    br = -4*a**3*w*r*x/(sigma*n)
    bx = 2*a*(r*n.diff(r)-n)/(n*sigma)
    zero(X*om.diff(x)/delta-br)
    zero(-X*om.diff(r)/w-bx)
    zero((X*bx).diff(r)-(X*br).diff(x))
    zero((delta*ar).diff(r)+(w*ax).diff(x)+delta*br**2+w*bx**2)
    zero((delta*br).diff(r)+(w*bx).diff(x)-delta*br*ar-w*bx*ax)
    zero(ax+2*x/w+4*r*a**2*x*(r**2+a**2)/(sigma*n))
    m, j = sp.symbols("M J", positive=True)
    chi = j/m**2
    s = sp.sqrt(1-chi**2)
    kappa, omega = s/(2*m*(1+s)), chi/(2*m*(1+s))
    jac = sp.Matrix([kappa, omega]).jacobian([m, j]).det()
    zero(jac+1/(4*m**5*s*(1+s)**2))
    zero((m*s).diff(m)-(1+chi**2)/s)
    print("PASS  Kerr twist, vacuum identities, regular angular remainder and charge Jacobian")


def exact_generator():
    m, z, s, t, x, y = sp.symbols("m z s t x y", real=True)
    d = m + z - s
    h = (m+s+z*(2*t-1))*(y+s+t*d)+z*t*(2*s+t*d)*(x-1)
    other = (m+s+z*(2*t-1))*(y-s)+(2*s+d*t)*(m+s+z*((1+x)*t-1))
    zero(h-other)
    k = 2*s*(m+s-z)*t+(m*m-s*s+6*s*z-z*z)*t**2+2*z*d*t**3
    numerator = (2*(y*h.diff(y)-x*h.diff(x))*h
                 -2*((y*y-s*s)*h.diff(y)**2+(1-x*x)*h.diff(x)**2))
    zero(numerator-k.diff(t)*h+2*k*h.diff(t))
    zero(k.subs(t, 0))
    zero(k.subs(t, 1)-(m+s+z)**2)
    zero(h.subs(t, 1)-(m+s+z)*(y+m+z*x))
    g = y+m+z*x
    v = sp.diff(g**-2, m, 2)
    zero(v/2+z*v.diff(z)/4-3*((y+m)**2-z**2*x**2)/g**6)
    print("PASS  scalar kernel, exact total derivative, endpoints and sourced equation")


def exact_comparison():
    x, q, d = sp.symbols("x q d", real=True)
    t, w = x**2, 1-x**2
    h, p0 = 1+q*t, (1+q)**2-q*d*w
    c = q/h-q*d/p0
    zero(c-(1+q-d)*q*(1+q)/(h*p0))
    h0 = 4*(1-q*q*t)/h**2
    zero(4-4*t*(q/h)*(2+w*q/h)-h0)
    p = 4*q*x*w/h
    zero(h0-p.diff(x)-4+4*q*w/h**2)
    zero(2*(1+t)**2-16*t*w-(1-3*t)**2*2)
    b = 3+q+q*(1-q)*t
    zero(q*(b**2-4*(1+q)**2)
         -q*(1-q)*(5+3*q+2*q*(3+q)*t+q**2*(1-q)*t**2))
    zero((1+q)**2-q*(1-q)*(5+3*q)-(3*(q-sp.Rational(1,2))**2+sp.Rational(1,4)+3*q**3))
    for bound, radial, angular in [(25, 197, 4+2*sp.sqrt(2)), (36, 305, 4)]:
        slack = (bound-1)*(bound-sp.Rational(radial, 9))-angular**2-sp.Rational(145, 9)
        assert slack > 0
    print("PASS  comparison identities, bounded angular primitive and both completion-of-squares tests")


def exact_throat():
    x, c = sp.symbols("x c", real=True)
    w, h = 1-x**2, 1+x**2
    f, g = 2*x/h, -w/h
    zero(f*f+g*g-1)
    zero(-sp.diff(f, x)-2*g/h)
    zero(-sp.diff(g, x)+2*f/h)
    zero(-2*w*f/h-4*x*g/h)
    zero(w*(sp.diff(f, x)**2+sp.diff(g, x)**2)+4*g*g/w-8*w/h**2)
    psi = 1+c*(1-3*x**2)
    denom = sp.integrate(psi**2/4+w*psi.diff(x)**2, (x, 0, 1))
    numer = sp.integrate(8*w*psi**2/h**2, (x, 0, 1))
    zero(denom-sp.Rational(1, 4)-5*c**2)
    zero(numer-4-2*c*(40-12*sp.pi)-c**2*(304-96*sp.pi))
    ratio = (1+numer/denom).subs(c, sp.Rational(1, 36))
    zero(ratio-(8697-960*sp.pi)/329)
    print("PASS  two limiting near-throat Rayleigh ratios", float(ratio))


def sample_coefficients():
    # Dimensionless variables avoid subtracting nearly equal horizon radii.
    z = np.linspace(0, 1, 81)[:, None, None]
    q = z*z
    d = (1-z)**2 * np.linspace(0, 1, 57)[None, :, None]
    lam = (1+q-d)/2
    x = np.cos(np.linspace(0, np.pi, 111))[None, None, :]
    w, t = 1-x*x, x*x
    h, n = 1+q*t, (1+q)**2-q*d*w
    bu = -4*z**3*lam*w*x*np.sqrt(d)/(h*n)
    bt = -2*z*lam*np.sqrt(w)*(3+q+q*(1-q)*t)/(h*n)
    au = 2*np.sqrt(d)*(h**2-q*lam*w*(1-q*t))/(h*n)
    c = 2*lam*q*(1+q)/(h*n)
    gap = 4-au**2-4*t*c*(2+w*c)
    b2 = bu**2+bt**2
    dp = 4*q*(1-(3+q)*t-q*t*t)/h**2
    v = np.maximum(2*b2, b2+gap)
    assert np.abs(bu).max() < 1/6 and np.abs(bt).max() <= 2+1e-12
    assert gap.min() > -1e-12 and gap.max() <= 4+1e-12
    assert np.max(v-dp) <= 5+1/18
    print("PASS  supplemental parameter grid", v.size, "points, including endpoint limits")
    print("      sampled maximum V - p' = %.9f  (sampling only)" % np.max(v-dp))


if __name__ == "__main__":
    exact_kerr()
    exact_generator()
    exact_comparison()
    exact_throat()
    sample_coefficients()
