"""Exact checks for the neutral Kerr thermodynamics to second order in lambda.

Run with Python 3 and SymPy. No other project file is used. G4=1.
E=E(s) is arbitrary except during the direct series comparison.
Coefficients with subscript 2 multiply lambda**2, without a factorial.
W = S - pi*lambda/2. At fixed physical S, evaluate every W formula
at W=S-pi*lambda/2 and re-expand its zeroth order term as explained below.
"""
import sympy as sy

m, t, pi, e, ep, epp = sy.symbols("m t pi E Eprime Esecond")
# Use the signed half-angle parameter. Identities hold in Q(m,t,pi,E,E',E'').
c = 2*t/(1+t**2)
s = (1-t**2)/(1+t**2)
h = 1+s
D = 2-2*s-s**2
W = 2*pi*m**2*h
j = m**2*c
T = s/(4*pi*m*h)
o = c/(2*m*h)
beta, eta = 1/T, -o/T
U = -e/(4*m**3)
k = pi/2


def check(name, expr):
    test = sy.cancel(expr)
    if test != 0:
        raise AssertionError((name, sy.factor(test)))
    print("ok", name)


def dt(x):
    return sy.diff(x, t)+sy.diff(s, t)*(ep*sy.diff(x, e)+epp*sy.diff(x, ep))


def ds(x):
    return sy.factor(dt(x)/sy.diff(s, t))


def jac(f, g):
    return sy.diff(f, m)*dt(g)-sy.diff(g, m)*dt(f)


def partial(f, wrt, held):
    return sy.factor(jac(f, held)/jac(wrt, held))


# The six independent input combinations entering the table.
A = 3*e+c**2*ep
B = 3*e-s*h*ep
P = (1-s+s**2)*e-s*c**2*ep
Q = s*h*ep-(1-s)*e
N = 2*c**2*ep-3*s*e
Y = 3*e/h+2*ep
Z = (1-s)*e+c**2*ep

# First route: entropy in ADM coordinates and its derivatives.
w2 = pi*h*e/(m**2*s)
T2 = P/(8*pi*m**5*s*h)
o2 = c*Q/(4*m**5*s*h)
check("entropy mass gradient", partial(W, m, j)-beta)
check("entropy angular momentum gradient", partial(W, j, m)-eta)
check("Massieu Jacobian", jac(beta, eta)/jac(m, j)+8*pi**2*h/(m**2*s**4))
check("temperature at M,J", partial(w2, m, j)+T2/T**2)
check("angular velocity at M,J", partial(w2, j, m)+o2/T-o*T2/T**2)
check("microcanonical integrability", partial(-T2/T**2, j, m)
      -partial(-o2/T+o*T2/T**2, m, j))
check("first law d(lambda) constant term", T*k-k*T)
check("first law d(lambda) linear term", 2*T*w2+2*U)
check("Smarr at order zero", m-2*T*W-2*o*j)
# At order one, T*k is cancelled by Psi_0=-k*T.
check("Smarr at order two", T*w2+T2*W+o2*j+2*U)
check("Davies denominator", partial(T, m, j)-D/(4*pi*m**2*s*h))
check("fixed Omega static and rotating branches", partial(T, m, o)+1/(4*pi*m**2*h))
check("Legendre factors", -T*w2-U)

# Second route: differentiate thermodynamic potentials in their natural charts.
# All of G(T,Omega), F(T,J), M(W,J), K(W,Omega) have second-order term U.
# Each row is (chart, M2, J2, W2, T2, Omega2) as functions of the Kerr label.
gS, gJ = pi*h*A/m**2, c*B/(2*m**2)
fS, fo = pi*h*N/(m**2*D), c*B/(4*m**5*h*D)
uT, uo = -N/(16*pi*m**5*h), c*Y/(8*m**5)
kT, kJ = A/(8*pi*m**5*h**2), -c*Y/(2*m**2)
check("G_S", partial(U, T, o)+gS)
check("G_J", partial(U, o, T)+gJ)
check("G from beta, eta: M", partial(beta*U, beta, eta)-e/(2*m**3))
check("G from beta, eta: J", partial(beta*U, eta, beta)-gJ)
check("F_S", partial(U, T, j)+fS)
check("F_Omega", partial(U, j, T)-fo)
check("M_T", partial(U, W, j)-uT)
check("M_Omega", partial(U, j, W)-uo)
check("K_T", partial(U, W, o)-kT)
check("K_J", partial(U, o, W)+kJ)
check("Kerr inversion in W,J", m**2-W/(4*pi)-pi*j**2/W)
check("Kerr inversion in W,Omega", (1-o**2*W/pi)*m**2-W/(4*pi))
check("Gibbs differential 0", partial(m/2, T, o)+W)
check("Gibbs differential 1", partial(m/2, o, T)+j)
check("Helmholtz differential 0", partial(m-T*W, T, j)+W)
check("Helmholtz differential 1", partial(m-T*W, j, T)-o)
check("mixed potential differential 0", partial(m-o*j, W, o)-T)
check("mixed potential differential 1", partial(m-o*j, o, W)+j)
check("mixed M,Omega", partial(o, j, m)-1/(2*m**3*s*h))
check("mixed T,J invertibility", partial(j, o, T)+2*m**3*h*D)
check("fixed S inverse rotational susceptibility", partial(o, j, W)-1/(4*m**3))
check("M2 reconstructed from G", U+T*gS+o*gJ-e/(2*m**3))
check("M2 reconstructed from F", U+T*fS+P/(2*m**3*D))

# Third route: insert the corrected charges from each chart in the ADM chart.
mu_star = Q/(2*(2+s))
rows = [
    ("J,Omega", mu_star/m**3, 0, pi*h*(e+4*mu_star)/(m**2*s),
        (P+2*D*mu_star)/(8*pi*m**5*h*s), 0),
    ("T,Omega", e/(2*m**3), gJ, gS, 0, 0),
    ("T,J", -P/(2*m**3*D), 0, fS, 0, fo),
    ("W,J", U, 0, 0, uT, uo),
    ("W,Omega", U+o*kJ, kJ, 0, kT, 0),
    ("M,Omega", 0, -c*Q/(2*m**2), pi*h*((2-s)*e+c**2*ep)/m**2,
     e/(8*pi*m**5*h), 0),
    # The next three inversions require c != 0.
    ("M,T", 0, h*P/(2*m**2*c), pi*h*Z/m**2, 0, e/(4*c*m**5)),
    ("M,W", 0, h*e/(2*c*m**2), 0, -Z/(8*pi*m**5*h), (e+Z)/(4*c*m**5)),
    ("W,T", -Z/(2*m**3*(2+s)), -h*N/(2*c*m**2*(2+s)), 0, 0, A/(4*c*m**5*(2+s))),
]
for chart, mass, spin, entropy, temperature, velocity in rows:
    for label, base, correction, answer in [
        ("W", W, w2, entropy), ("T", T, T2, temperature), ("Omega", o, o2, velocity)
    ]:
        check(chart+" back-substitution: "+label, correction-answer
              +partial(base, m, j)*mass+partial(base, j, m)*spin)

# The transformation at fixed physical entropy has a quadratic feedback term.
# Revert S(M,J,lambda) replacing M by m+lambda*m1+lambda**2*m2.
m1 = -k*T
m2 = U+k**2*partial(T, W, j)/2
check("physical S, J linear term", m1*beta+k)
check("physical S, J quadratic term", m2*beta+m1**2*partial(beta, m, j)/2+w2)
check("physical S, J Smarr feedback at order one", m1-2*(
      -k*partial(T, W, j)*W-k*partial(o, W, j)*j-k*T))

# Second response derivatives; a prime here always means d/ds.
alpha = -4*pi*m**3*h*c*(2+s)
alpha2 = 2*pi*h*c*((2-s)*B+c**2*ds(B))/m
C0 = -2*pi*m**2*s*h**2
I0 = -2*m**3*h*D
C2 = pi*s*h*((3-s)*A+c**2*ds(A))/m**2
I2 = h*((2-2*s+s**2)*B-s*c**2*ds(B))/m
check("C_Omega", T*partial(W, T, o)-C0)
check("J_T|Omega", partial(j, T, o)-alpha)
check("Maxwell G order two", partial(gJ, T, o)-partial(gS, o, T))
check("isothermal rotational response", partial(gJ, o, T)-I2)
check("thermal response at fixed Omega", T*partial(gS, T, o)-C2)
check("cross response in Gibbs chart", partial(gJ, T, o)-alpha2)
check("Gibbs response determinant", C0*I0/T-alpha**2+32*pi**2*m**6*h**3)
check("C_J zeroth order", T*partial(W, T, j)-4*pi*m**2*s*h/D)
check("C_J second order", T*partial(fS, T, j)-2*pi*s*(
    -s*h*N*D+c**2*((N+h*ds(N))*D-h*N*ds(D)))/(m**2*D**3))
check("adiabatic susceptibility at fixed W,Omega", partial(kJ, o, W)
      +2*((2*s-1)*Y-c**2*ds(Y))/m)
# The moving location of the Davies fold is well-defined at fixed J.
# At D=0, T0,MM = -c**2/(pi*m**3*s**2).
check("Davies curvature modulo D", partial(partial(T, m, j), m, j)
      +c**2/(pi*m**3*s**2)-D*partial(1/(4*pi*m**2*s*h), m, j))

# Displace the Davies point independently in two ensembles.
f = P/(s*h)
delta_s = (-5*s*f+2*c**2*ds(f))/4
delta_m = s*delta_s/(2*c**2)
check("temperature stationarity at displaced fold",
      partial(T2,m,j)-delta_m*c**2/(pi*m**6*s**2))
delta_s_aux = -m*I2/(4*h**2)
# In the grand chart, the actual spin is J/M^2, not the Kerr label.
label_shift = -s**(-1)*c*(gJ*m**2-2*c*m**3*e/(2*m**3))
check("ADM spin conversion at fixed T,Omega", label_shift+c**2*(B-2*e)/(2*s))
residual = sy.cancel((delta_s-delta_s_aux-label_shift)/D)
# Regularity of residual on the fold implies exact agreement there.
if sy.gcd(sy.denom(residual), sy.numer(sy.cancel(D))) != 1:
    raise AssertionError("pole on the Davies fold")
print("ok independent fold shift from I_T=0 after conversion")
# Compare I_S and C_J obtained as Schur complements in the Gibbs chart
# with the direct result at fixed W,Omega or T,J after shifting the labels.
IS2_G = I2-2*T*alpha*alpha2/C0+T*alpha**2*C2/C0**2
CJ2_G = C2-2*T*alpha*alpha2/I0+T*alpha**2*I2/I0**2
check("Schur complement for I_S", IS2_G-partial(kJ,o,W)-partial(4*m**3,W,o)*gS)
check("Schur complement for C_J", CJ2_G-T*partial(fS,T,j)
      -partial(4*pi*m**2*s*h/D,j,T)*gJ)
# Compare with Monteiro, Perry, Santos, arXiv:0903.3256 (95)-(96).
rp, a0 = m*h, m*c
CJ0 = 4*pi*m**2*s*h/D
check("Kerr C_J in horizon variables", CJ0
      -2*pi*(rp**2-a0**2)*(rp**2+a0**2)**2/(3*a0**4+6*rp**2*a0**2-rp**4))
check("Kerr C_J times I_T", CJ0*I0+pi*(rp**2+a0**2)**2*(rp**2-a0**2)/rp)

# Independent substitution of the closed function around zero spin.
# theta=2 arctan(t), L=log(1-t^2)-log(1+t^2)/2 and dI/dt=2L/(1+t^2).
# The order-11 zero is checked explicitly before removing the denominator.
R = 4*s**8-4*s**7-12*s**6+13*s**5+13*s**4-18*s**3-s**2+4*s+4
def cut(expr, n):
    return sy.series(expr, t, 0, n).removeO().expand()


theta = 2*sum((-1)**i*t**(2*i+1)/(2*i+1) for i in range(9))
L = sum((sy.Rational((-1)**i, 2)-1)*t**(2*i)/i for i in range(1, 9))
integral = sy.integrate(cut(2*L/(1+t**2), 17), t)
numerator = sum(cut(sy.cancel(piece), 18) for piece in (
    c**3*R, -2*theta*s*(s-1)**2*(s+3)*c**2,
    2*h*s*(5-2*s**2)*c*L, -6*h*integral
))
check("exact cancellation before division by t**11", cut(numerator, 11))
series_e = cut(numerator/(64*h*c**11), 7)
series_ep = cut(sy.diff(series_e,t)/sy.diff(s,t), 6)
print("E in t through t**6 =", series_e)
print("Eprime(1) =", series_ep.subs(t, 0))

# Static checks in two different thermodynamic charts.
static = {t: 0, e:series_e.subs(t,0), ep:series_ep.subs(t,0)}
for label, coeff, expected in [
    ("M,J entropy", w2, 73*pi/(1920*m**2)),
    ("M,J temperature", T2, 73/(61440*pi*m**5)),
    ("M,J velocity", o2, 0),
    ("Gibbs mass", e/(2*m**3), 73/(7680*m**3)),
    ("Gibbs entropy", gS, 73*pi/(640*m**2)),
    ("Gibbs spin", gJ, 0),
    ("Gibbs C_Omega", C2, 73*pi/(320*m**2)),
    ("Gibbs C_J", CJ2_G, 73*pi/(320*m**2)),
    ("Gibbs I_T", I2, sy.Rational(5281,35840)/m),
    ("Gibbs I_S", IS2_G, sy.Rational(5281,35840)/m),
    ("Gibbs alpha", alpha2, 0),
]:
    check("static "+label,sy.cancel(coeff).subs(static)-expected)

# Print each comparison as an exact equality in Q[[t]].
def compare(label, value, coefficients):
    predicted = sum(sy.Rational(x,y)*c**(2*i) for i,(x,y) in enumerate(coefficients))
    evaluated = value.subs({e:series_e,ep:series_ep})
    check(label, cut(sy.cancel(evaluated-predicted), 2*len(coefficients)))


compare("Cano-Ruiperez (44) velocity", -64*m**5*o2/c, [
    (1193,8960), (173137,806400), (9251171,35481600)])
compare("Cano-Ruiperez (46) temperature", 128*pi*m**5*T2, [
    (73,480), (2965,21504), (228349,1290240), (30077567,141926400)])
compare("Cano-Ruiperez (63) entropy", 64*m**2*w2/pi, [
    (73,30), (7667,6720), (403147,403200), (271959,281600)])

