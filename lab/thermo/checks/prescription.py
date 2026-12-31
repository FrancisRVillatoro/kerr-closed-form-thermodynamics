"""Exact controls for scalar inversion, the horizon and Noether normalization."""
import sympy as sp


def zero(expr):
    residual = sp.cancel(expr)
    assert residual == 0, sp.factor(residual)


s,x,m,u,y,t = sp.symbols("s x m u y t")
h = 1+s
q = sp.symbols("q", positive=True)
Delta = y*(y+2*s)
w = 1-x*x
a = m+s-u
c = m+s+u
l = a+2*u*t
g = 2*s+(c-2*s)*t
d = a+u*t*(1+x)
H = l*y+g*d
K = 2*s*a*t + (m*m-s*s+6*s*u-u*u)*t**2 + 2*u*(c-2*s)*t**3
zero(2*((y+s)*H.diff(y)-x*H.diff(x))*H
     -2*(Delta*H.diff(y)**2+w*H.diff(x)**2)
     -K.diff(t)*H+2*K*H.diff(t))
zero(K.subs(t,0))
zero(K.subs(t,1)-c*c)
zero(H.subs(t,1)-c*(y+m+s+u*x))
rhs = (y+m+s+u*x)**(-2)
v = rhs.diff(m,2)
zero(v/2+u*v.diff(u)/4-3*(y+m+s-u*x)/(y+m+s+u*x)**5)
# Direct differentiation of the partial fraction primitive at y=0.
den = m*m-s*s-u*u-2*s*u*x
zero((g.diff(t)/g-d.diff(t)/d)*g*d-den)
zero((g/d).subs(t,1)/(g/d).subs(t,0)-a*c/(2*s*(m+s+u*x)))
print('Parameter kernel, source transport and horizon primitive verified.')

# Schwarzschild checks from the differential equation.
r=sp.symbols("r",positive=True)
Z=-1/(8*r)-1/(8*r**2)-1/(6*r**3)
zero(sp.diff(r*(r-2)*Z.diff(r),r)-3/r**4)
zero(Z.subs(r,2)+sp.Rational(11,96))
E=-2*sp.integrate(3*Z/r**4,(r,2,sp.oo))
zero(E-sp.Rational(73,3840))
W=-4*2*Z.subs(r,2)/2**3
zero(W-sp.Rational(11,96))
zero(2*E-W+sp.Rational(49,640))

# Area shift with rational half-angle parametrization, m=1.
b=sp.symbols("b", real=True)
c0=2*b/(1+b*b)
s0=(1-b*b)/(1+b*b)
h0=1+s0
I0=((h0-sp.I*c0)**(-5)-(h0+sp.I*c0)**(-5))/(5*sp.I*c0)
zero(48*4*h0*I0/128-sp.Rational(3,40)*(4*s0**2+2*s0-1)/h0**2)
print('Static normalization, horizon area and scheme transfer verified.')

# Coefficient limit at fixed T,J in the odd sector.
P=1080*s**5-1620*s**4-3228*s**3+848*s**2+1501*s-9
q0=sp.sqrt(1-s**2)
L=sp.log(s)-sp.log((1+s)/2)/2
theta=sp.acos(s)
R=4*s**8-4*s**7-12*s**6+13*s**5+13*s**4-18*s**3-s**2+4*s+4
# I derivative is -L/q0. Its constant at zero is immaterial.
Ival=sp.Symbol("Ival")
total=R/(64*h*q0**8)-theta*s*(s-1)**2*(s+3)/(32*h*q0**9)+s*(5-2*s**2)*L/(32*q0**10)-3*Ival/(32*q0**11)
diff=P/(6720*h*q0**4)+(16*s**4-12*s**2+1)*theta/(40*q0**5)+(16*s**5-20*s**3+5*s)*L/(20*q0**6)
prime=((total-diff).diff(s)-total.diff(Ival)*L/q0)/2
zero(sp.limit(prime,s,0,dir='+')+sp.Rational(493,3360)+3*sp.pi/128)
print('Odd coefficient limit at fixed T,J verified.')

# Carter contraction with the stationary Killing field.
D,Hr,Sig,om=sp.symbols("D Hr Sigma Omega",positive=True)
Y00,Y03,Y33=sp.symbols("Y00 Y03 Y33")
A=1-q*w*om
B=Hr*om-q
dt0=Hr/sp.sqrt(D*Sig)
dt3=q*sp.sqrt(w/Sig)
chi0=sp.sqrt(D/Sig)*A
chi3=sp.sqrt(w/Sig)*B
direct=Sig*(dt0*(Y00*chi0+Y03*chi3)-dt3*(Y03*chi0+Y33*chi3))
target=Hr*A*Y00-q*w*B*Y33+sp.sqrt(w/D)*(Hr*B-q*D*A)*Y03
zero(direct-target)
zero(((r*r+q*q)*q/(2*h)-q-q*(r-h)*(r+h)/(2*h)).subs(q,q0))
print('Volume contraction and regular horizon factor verified.')
