"""Exact charge transformations, cold logarithms and the first projection.

Python 3 and SymPy only. No imports from the thermodynamic or metric code.
This is an algebra check, not a proof of the stationary first law.
"""
import sympy as sp

def check(expr):
    residual = sp.factor(expr)
    if residual != 0:
        raise ArithmeticError(str(residual))

m,z = sp.symbols("m z", real=True)
s = (1-z**2)/(1+z**2)
c = 2*z/(1+z**2)
h = 1+s
J = m**2*c
T = s/(4*sp.pi*m*h)
Om = c/(2*m*h)
E,Ep = sp.symbols("E Ep")
G2 = -E/(4*m**3)
S2 = sp.pi*h*E/(s*m**2)

def diff(F,arg):
    return sp.diff(F,arg)+sp.diff(F,E)*Ep*sp.diff(s,arg)

def jacobian(F,H):
    return sp.factor(diff(F,m)*diff(H,z)-diff(F,z)*diff(H,m))

check(jacobian(T,Om)/jacobian(m,J)+1/(8*sp.pi*m**5*s*h**2))
T2 = -T**2*jacobian(S2,J)/jacobian(m,J)
O2 = -T*jacobian(m,S2)/jacobian(m,J) + Om*T2/T
check(T2-((1-s+s**2)*E-s*c**2*Ep)/(8*sp.pi*m**5*s*h))
check(O2-c*(s*h*Ep-(1-s)*E)/(4*m**5*s*h))
check(jacobian(Om,J)/jacobian(m,J)+c*(s+2)/(2*m**2*h*s))
Sp = -jacobian(G2,Om)/jacobian(T,Om)
Jp = -jacobian(T,G2)/jacobian(T,Om)
Mp = G2+T*Sp+Om*Jp
check(Sp-sp.pi*h*(3*E+c**2*Ep)/m**2)
check(Jp-c*(3*E-s*h*Ep)/(2*m**2))
check(Mp-E/(2*m**3))
for A,A2 in ((T,T2),(Om,O2)):
    check(A2+(Mp*jacobian(A,J)+Jp*jacobian(m,A))/jacobian(m,J))
print("Signed spin Jacobians, fixed-charge and fixed-potential coefficients verified.")

s,a,b,d,e,g,L,w0,i0 = sp.symbols("s a b d e gamma log_s w0 i0")
h = 1+s
E = a+s*(b*L+d)+s**2*e
Ep = sp.diff(E,s)+sp.diff(E,L)/s
W = b*L+w0
I = -g*L+i0
# Omitted powers of s in W and I first enter mu at s^3 log s or higher.
mu = (s**2*(I+W/h)-(1+s**2)*E+s*(1-s**2)*Ep)/(2*(2-s**2))
K = ((1-s+s**2)*E-s*(1-s**2)*Ep)/(2*s**2)
Kseed = K+mu*(2-2*s-s**2)/s**2
A = h*E/s-W
Aseed = A+4*h*mu/s
O = (s*h*Ep-(1-s)*E)/(4*s*h)
Oseed = O-mu*(s+2)/(2*h*s)
check(I-2*Kseed-Aseed/h)
check(sp.series(mu,s,0,3).removeO()+a/4-s*b/4-s**2*((b-g)*L+i0+w0+e-3*a/2)/4)
check(sp.series(sp.diff(mu,L),s,0,3).removeO()-(b-g)*s**2/4)
check(sp.series(K,s,0,0).removeO()-a/(2*s**2)+(a+b)/(2*s))
check(sp.series(sp.diff(K,L),s,0,1).removeO()+b/2)
check(sp.series(O,s,0,1).removeO()+a/(4*s)-(2*a+b)/4)
check(sp.series(sp.diff(O,L),s,0,2).removeO()-b*s/2)
check(sp.series(Oseed,s,0,1).removeO()-3*a/8)
check(sp.series(sp.diff(Oseed,L),s,0,2).removeO()-(b+g)*s/4)
check(sp.series(sp.diff(Kseed,L),s,0,1).removeO()+g/2)
print("Cold charge and seed coefficients verified channel by channel.")

# Compute the projection via beta integrals and a finite binomial transform.
# F_i depends only on x^2; t=x^2/(1+x^2) in [0,1/2] and u=2t.
x,u = sp.symbols("x u", real=True)
y = 1+sp.I*x
p = y**-3
Z0 = -sp.log(y)/4-sp.Rational(3,8)+1/(8*y)-1/(8*y**2)-1/(4*y**3)
B = sp.Rational(1,4)+(1-x**2)*sp.diff(Z0,x,2)
for label,proj,val in (("GB",sp.re,1097),("CS",sp.im,975)):
    F = sp.cancel(proj(p)*proj(B))
    # (2/pi) integral sqrt(1-x^2) F dx, transformed to u=2*x^2/(1+x^2)
    # equals (4*sqrt(2)/pi) integral u^-1/2 (1-u)^1/2 F/(2-u)^2 du.
    poly = sp.Poly(sp.cancel(F.subs(x,sp.sqrt(u/(2-u)))/(2-u)**2),u)
    result = sum(4*c*sp.gamma(k+sp.S.Half)*sp.gamma(sp.Rational(3,2))/
                 (sp.pi*sp.gamma(k+2)) for (k,),c in poly.terms())
    # Multiply the rational beta sum by the remaining square root.
    result = sp.factor(result*sp.sqrt(2))
    check(result-val*sp.sqrt(2)/2048)
    print(label,"first sine projection =",result)

# Coefficients of log(s) in E and D. The Clausen primitive contributes
# -arcsin(s), from its derivative -L_s/sqrt(1-s^2).
q = sp.sqrt(1-s**2)
Elog = s*(5-2*s**2)/(32*q**10)+3*sp.asin(s)/(32*q**11)
Dlog = (16*s**5-20*s**3+5*s)/(20*q**6)
alpha = 3*sp.sqrt(2)/16
for label,energy,el3,wlog1,il1,ml3 in (
        ("GB",(Elog+Dlog)/2,sp.Rational(1,2),0,-alpha,(sp.Rational(1,4)-alpha)/4),
        ("CS",(Elog-Dlog)/2,sp.Rational(3,4),-sp.Rational(3,4),0,sp.Rational(3,16))):
    energy = sp.series(energy,s,0,4).removeO()
    check(energy.coeff(s,3)-el3)
    wlog = energy.coeff(s,1)+wlog1*s
    ilog = -g+il1*s
    mlog = (s**2*(ilog+wlog/(1+s))-(1+s**2)*energy
            +s*(1-s**2)*sp.diff(energy,s))/(2*(2-s**2))
    check(sp.series(mlog,s,0,4).removeO().coeff(s,3)-ml3)
    print(label,"[s^3 log s]E =",el3," [s^3 log s]mu =",ml3)
