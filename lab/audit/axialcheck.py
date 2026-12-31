"""Exact Schwarzschild strip metric. Requires SymPy, with no numerical input."""
import sympy as sp

r, z = sp.symbols("r z", positive=True)
Delta = r * (r - 2)
p = -1/(8*r) - 1/(8*r**2) - 1/(6*r**3)
pr, prr = sp.diff(p,r), sp.diff(p,r,2)
H00 = -pr/r**2
H11 = Delta*prr/r**2 - H00
H22 = Delta*pr/r**3
S00 = 2*(H22-H11)/r**3
S11 = 2*Delta*pr**2/r**2 - 2*(H00+H22)/r**3
S33 = (H00-H11+2*H22)/r**3
F = sp.cancel(r**2*(S33-S00))
assert sp.cancel(F-Delta*prr/r**3)==0

# z = sqrt(1-2/r). All integrands reduce to polynomials.
R = 2/(1-z**2)
Rz = sp.diff(R,z)
sqrtD = 2*z/(1-z**2)

def primitive(poly,lower,upper):
    return sp.integrate(sp.Poly(sp.cancel(poly),z).as_expr(),(z,lower,upper))

er = sp.cancel(-primitive(F.subs(r,R)*Rz*sqrtD,0,z)/sqrtD**3)
e_z = -primitive(er*Rz,z,1)
G = sp.cancel((2*r**2*S33+2*Delta*er/r).subs(r,R)*Rz)
f_z = primitive(primitive(G,0,z)/z,z,1)
e, f = [sp.factor(j.subs(z**2,1-2/r)) for j in (e_z,f_z)]
assert sp.cancel(Delta*sp.diff(e,r,2)+3*(r-1)*sp.diff(e,r)+F)==0
assert sp.cancel(sp.diff(Delta*sp.diff(f,r),r)+2*r**2*S33+2*Delta*sp.diff(e,r)/r)==0

# Independent radial and angular Ricci equations for
# -exp(2A)dt^2 + exp(2B)(du^2 + dOmega^2).
def du(expr):
    return sp.cancel(sp.diff(expr,z)*(1-z**2)/2)

A, B = sp.log(z), sp.log(R)
dA, dB = e_z-f_z/2, f_z/2
cross = du(A)*du(dB)+du(dA)*du(B)
Ruu = -2*du(du(dB))-du(du(dA))-2*du(A)*du(dA)+cross
Rth = -du(du(dB))-2*du(B)*du(dB)-cross
Rtt = du(du(dA))+2*du(A)*du(dA)+cross
assert sp.cancel(Ruu-(r**2*S11).subs(r,R))==0
assert sp.cancel(Rth-(r**2*S33).subs(r,R))==0
assert sp.cancel(Rtt-(r**2*S00).subs(r,R))==0

mu = sp.limit(r*f/2,r,sp.oo)
eh,fh = e.subs(r,2),f.subs(r,2)
area = 4*fh - 8*mu
temperature = eh - fh + mu
assert mu==sp.Rational(1117,147840)
assert eh==-sp.Rational(41,19712)
assert fh==-sp.Rational(2383,591360)
assert area==-sp.Rational(49,640)
assert temperature==sp.Rational(73,7680)
for label,val in (("e",e),("f = 2v",f),("e_H",eh),("f_H",fh),("mu",mu),
                  ("K_seed",eh-fh),("A_2/(4 pi) at fixed charges",area),
                  ("T_2/T_0 at fixed charges",temperature)):
    print(label,"=",val)
print("All static strip Ricci components and both charge subtractions passed.")
