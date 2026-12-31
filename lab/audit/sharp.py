"""Independent exact checks of the form bounds, manuscript Appendix D.

Run with Python 3 and SymPy. No collocation data, numerical grid, or imports
from the other inverse checks are used. Polynomial certificates apply on
0 <= z,t <= 1, q=z**2, 0 <= d <= (1-z)**2, lam=(1+q-d)/2.
The radial limiting and density arguments remain analytic.
"""

import sympy as sp

Q = sp.Rational


def zero(expr):
    residual = sp.factor(expr)
    if residual != 0:
        raise AssertionError(residual)


def matrix_zero(mat):
    for entry in mat:
        zero(entry)


def positive(value):
    if not (value > 0):
        raise AssertionError(value)


def kerr_reduction():
    """Differentiate X, omega at fixed physical spin before rescaling."""
    r, x, a, z, lam = sp.symbols("r x a z lam", real=True)
    t, w, q = x**2, 1-x**2, z**2
    delta = r*r-2*r+a*a
    n = (r*r+a*a)**2-a*a*delta*w
    sigma = r*r+a*a*x*x
    X, omega = w*n/sigma, 2*a*r/n
    # Positive spin a=z/lam suffices. Changing its sign reverses B only.
    def scaled(expr):
        return sp.cancel(expr.subs({r: 1/lam, a: z/lam}))

    d = 1+q-2*lam
    H, P = 1+q*t, (1+q)**2-q*d*w
    g = 3+q+q*(1-q)*t
    C = q/H-q*d/P
    # These are Bu/sqrt(d), Btheta/sqrt(w), Au/sqrt(d), Atheta*sqrt(w).
    zero(scaled(r*X*omega.diff(x)/delta) + 4*lam*z**3*w*x/(H*P))
    zero(scaled(X*omega.diff(r)/w) + 2*lam*z*g/(H*P))
    zero(scaled(r*X.diff(r)/X) - 2*(H**2-q*lam*w*(1-q*t))/(H*P))
    zero(scaled(-w*X.diff(x)/X)-2*x*(1+w*C))
    print("PASS  Kerr coefficients from the axial metric and shift")


def pointwise_certificates():
    z, t, d = sp.symbols("z t d", real=True)
    q, w = z*z, 1-t
    lam, H = (1+q-d)/2, 1+q*t
    P = (1+q)**2-q*d*w
    C, g = q/H-q*d/P, 3+q+q*(1-q)*t
    zero(P-2*lam*(1+q)-d*H)
    zero(P-(1+q)*H-2*lam*q*w)
    zero(C-2*lam*q*(1+q)/(H*P))
    # |Bu| <= z²(1-z) w |x|, using 2z/(1+q) <= 1.
    zero(1+q-2*z-(1-z)**2)
    zero(Q(4,27)-z**2*(1-z)-(z-Q(2,3))**2*(z+Q(1,3)))
    zero(Q(4,27)-t*w**2-(t-Q(1,3))**2*(Q(4,3)-t))
    positive(Q(1,256)-Q(4,27)**3)
    # |Btheta| <= 2 sqrt(w)/H and its square is bounded by H0.
    zero(2*(1+q)-z*g-((1+q)*(1-z)**2*(2+z)+z*q*(1-q)*w))
    H0 = 4*(1-q**2*t)/H**2
    zero(H0-4*w/H**2-4*t*(1-q**2)/H**2)
    # Establish 0 <= DA <= H0+t/2 by isolating the nonnegative terms.
    num = H**2-q*lam*w*(1-q*t)
    zero(H*P-(1+q)*num-lam*q*w*(2*H+(1+q)*(1-q*t)))
    zero(1-q**2*t-(1-z)**2-z*(1-z)*(2+z+z**2)-z**4*w)
    gap0 = 4-4*t*C*(2+w*C)
    zero(gap0-H0-4*t*q*d/P*(2+w*(q/H+C)))
    zero(2+2*w*q/H-2*(1+q)/H)
    zero(Q(1,2)-8*z**2*(1-z)**2-8*(z-Q(1,2))**2*(Q(1,4)+z*(1-z)))
    # Bound Btheta² - 4qw/H² by (7/9)w. The three terms of the bracket
    # admit coefficientwise comparison with (5+3q)H².
    bracket = 5+3*q+2*q*(3+q)*t+q**2*(1-q)*t**2
    zero(q*(g**2-4*(1+q)**2)-q*(1-q)*bracket)
    zero((5+3*q)*H**2-bracket-4*q*(1+q)*t*H)
    v = q-Q(1,3)
    poly = 7*(1+q)**2-9*q*(1-q)*(5+3*q)
    zero(poly-27*q*v**2-43*(v-Q(8,129))**2-Q(108,387))
    # The primitive subtracts exactly the required 4qw/H² term.
    x = sp.symbols("x", real=True)
    p = 4*q*x*(1-x**2)/(1+q*x**2)
    dp = 4*q*(1-(3+q)*t-q*t*t)/H**2
    zero(p.diff(x)-dp.subs(t,x*x))
    zero(H0-dp-(4-4*q*w/H**2))
    zero(Q(7,9)-Q(7,9)*w-t/2-Q(5,18)*t)
    print("PASS  radial 1/16, angular 7/9 and potential certificates")


def form_comparison():
    # Jet expansions for both directions. Angular p' is integrated by parts
    # in x with dtheta acting as -sqrt(w) dx, so the resulting sign is +.
    f, h, bu, bt, au, at, c = sp.symbols("f h bu bt au at c", real=True)
    U = sp.Matrix([f,h])
    I = sp.Matrix([[0,1],[-1,0]])
    W = sp.Matrix([bu*f-au*h,bt*f-at*h])
    B, A = sp.Matrix([bu,bt]), sp.Matrix([au,at])
    Y = sp.Matrix(sp.symbols("y1 y2", real=True))
    T = sp.Matrix(sp.symbols("t1 t2", real=True))
    R2, b2 = U.dot(U), B.dot(B)
    gap = sp.symbols("gap", real=True)  # 4/w - |A|²
    for eps in [1,-1]:
        angular = c*U+eps*bt*I*U
        zero(angular.dot(angular)-(c*c+bt*bt)*R2)
        new_u, new_t = T+eps*bu*I*U, Y+eps*bt*I*U
        grad_delta = new_u.dot(new_u)+new_t.dot(new_t)-T.dot(T)-Y.dot(Y)
        if eps == 1:  # reference K, target J
            pot_delta = W.dot(W)-(A.dot(A)+gap)*h**2
            pot_cross = -2*f*h*B.dot(A)
        else:         # reference J, target K
            pot_delta = (A.dot(A)+gap)*h**2-W.dot(W)
            pot_cross = -2*f*B.dot(W)
        exact = grad_delta+pot_delta+2*c*U.dot(Y)
        bound_terms = (2*eps*bu*T.dot(I*U)+2*angular.dot(Y)+pot_cross
                       +2*b2*f*f+(b2-eps*gap)*h*h)
        zero(exact-bound_terms)
    q, t = sp.symbols("q t", real=True)
    frac = (1+4*q**2*t)/(1+q*t)**2
    zero(frac.diff(q)-2*t*(4*q-1)/(1+q*t)**3)
    zero(Q(25,6)-4*(1-t)*frac.subs(q,0)-(Q(1,6)+4*t))
    zero((Q(25,6)-4*(1-t)*frac.subs(q,1))*6*(1+t)**2-(11*t-1)**2)
    # R <= 2T. The difference of the completed squares is diagonal.
    radial = 1+4*(4+Q(7,9)+Q(2,256))+Q(4,16)
    zero(radial-Q(5873,288))
    y2, z2 = Q(25,6), 4+Q(1,256)
    margin = 21*(22-radial)-4*(y2+z2)
    zero(margin-Q(69,64))
    positive(margin)
    zero((sp.sqrt(22/Q(1,22))-1)/(sp.sqrt(22/Q(1,22))+1)-Q(21,23))
    print("PASS  both form expansions, angular orthogonality and exact margin", margin)


def quartic_test():
    x = sp.symbols("x", real=True)
    H, w = 1+x**2, 1-x**2
    S = sp.Matrix([[2*x,-w],[-w,-2*x]])/H
    I = sp.Matrix([[0,1],[-1,0]])
    parity = sp.diag(1,-1)
    matrix_zero(S.T*S-sp.eye(2))
    matrix_zero(S*S-sp.eye(2))
    matrix_zero(S.subs(x,-x)*parity+parity*S)
    # Divide the angular covariant derivative by -sqrt(w). Multiply the
    # potential row by sqrt(w). Both identities extend to either endpoint.
    matrix_zero(S.diff(x)+2*I*S/H)
    matrix_zero(sp.Matrix([[-2*w/H,-4*x/H]])*S-sp.Matrix([[0,2]]))
    psi = 63-7*x**2+2*x**4
    U = sp.Matrix([psi,0])
    def densities(V):
        dV = V.diff(x)
        DV = dV+2*I*V/H
        row = (-2*w*V[0]-4*x*V[1])/H
        radial = V.dot(V)/4
        return (sp.cancel(radial+w*DV.dot(DV)+row**2/w),
                sp.cancel(radial+w*dV.dot(dV)+4*V[1]**2/w))
    j, k = densities(U)
    js, ks = densities(S*U)
    zero(js-k)
    zero(ks-j)
    zero(j-k-8*w*psi**2/H**2)
    den = sp.integrate(k,(x,0,1))
    num = sp.integrate(sp.cancel(j-k),(x,0,1))
    zero(den-Q(99569,105))
    zero(num-Q(247376,7)+6336*sp.pi)
    ratio = sp.cancel(1+num/den)
    zero(ratio-(3810209-665280*sp.pi)/99569)
    # pi/4 = atan(1/2)+atan(1/3). Each alternating sum ending on the
    # positive term of order 25 gives a strict upper bound.
    def atan_upper(b):
        return sum((-1)**i*Q(1,(2*i+1)*b**(2*i+1)) for i in range(13))
    positive(Q(355,113)-4*(atan_upper(2)+atan_upper(3)))
    extra = ratio.subs(sp.pi,Q(355,113))-Q(1727616,100000)
    zero(extra-Q(30689,35160303125))
    positive(extra)
    print("PASS  limiting involution, parity exchange and quartic ratios", ratio.evalf(16))
    print("PASS  rational lower bound exceeds 17.27616 by", extra)


if __name__ == "__main__":
    kerr_reduction()
    pointwise_certificates()
    form_comparison()
    quartic_test()
