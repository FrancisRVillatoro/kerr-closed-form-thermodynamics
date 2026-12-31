"""Exact checks for the cold wedge. No imports from the previous work."""
import sympy as S

Q, i = S.Rational, S.I
m, u, R, s, x, y, t = S.symbols("m u R s x y t", real=True)
A = m*m-u*u
z = m+u*x
H = ((m+s+u*(2*t-1))*(R-s)
     +(2*s+(m-s+u)*t)*(m+s+u*((1+x)*t-1)))
a,b,c = [S.expand(H).coeff(t,j) for j in range(3)]
assert S.expand(a-(m+s-u)*(R+s))==0
P2 = S.expand(b*b-4*a*c)
origin = {R:0,s:0}
assert S.expand(P2.subs(origin)-A*A)==0
for v,w in [(R,x),(s,0)]:
    assert S.expand(P2.diff(v).subs(origin)+4*A*u*w)==0

def op(F):
    T=F.diff(m,2)
    return T/2+u*T.diff(u)/4

def phys(F):
    return S.cancel(F.subs({m:1,u:i}))

assert phys(op(1/A))==-Q(1,4)
assert phys(op(2*u*x/A**2))==-3*i*x/4
# Rational first derivative of the logarithm of the endpoint quotient.
lR=(2*a.diff(R)+b.diff(R)-2*u*x)/A-(a+b+c).diff(R)/(a+b+c)
assert S.cancel(lR.subs(origin)-(2*(m-u*x)/A-1/z))==0
L=S.log(A)-S.log(z)
D0=-phys(op(L/A))
DR=-phys(op((2*(m-u*x)/A-1/z)/A+2*u*x*L/A**2))
cy=DR.subs(x,(y-1)/i)
print("D_R in y = 1+ix:",S.factor(cy))
Z0=-S.log(y)/4-Q(3,8)+1/(8*y)-1/(8*y**2)-1/(4*y**3)
assert S.simplify(D0.subs(x,(y-1)/i)-S.log(2)/4-Z0)==0
# Horizon log coefficient after the two auxiliary derivatives.
D=A-s*s-2*s*u*x
test=S.cancel(op(1/D).subs(m,1)+2/D.subs(m,1)**3)
assert S.rem(S.fraction(test)[0],u**2+1-s*s,u)==0
p=1+i*x
w=1-x*x
c0=S.re(DR.subs(S.log(p),S.Symbol('L',real=True)+i*S.atan(x))).expand(complex=True)
c0=S.factor(c0.subs(S.arg(p),S.atan(x)))
U=S.factor(Q(1,8)-S.re(p**-3)/2)
V=S.factor(-c0+Q(3,2)*(S.re(p**-4)+x*S.im(p**-3)))
W=S.factor(Q(3,2)*(-S.re(p**-4)+x*S.im(p**-3)))
assert S.simplify(V+3*x*S.atan(x)/4+(3*x**8+4*x**6+16*x**4+36*x**2-3)/(4*(1+x*x)**4))==0
assert S.simplify(W+3*w**3/(2*(1+x*x)**4))==0
assert S.simplify(U.diff(x)-6*x*w/(1+x*x)**4)==0
assert U.subs(x,Q(2,5))<0<U.subs(x,Q(1,2))
r0=S.nsolve(U,x,Q(2,5),prec=48)
print("x0   V   W   V+W/2:",*(S.N(z.subs(x,r0),18) for z in [x,V,W,V+W/2]))

# Definite integrals along y=1+i*x. The logarithm has already been
# integrated by parts. The remaining partial fractions have poles 0 and 2.
def integral(F):
    ans=0
    for term in S.Add.make_args(S.apart(F,y)):
        n,d=S.fraction(term)
        assert not n.has(y)
        k=S.degree(d,y)
        d0=S.Poly(d,y).LC()
        poles=[p for p in (0,2) if S.expand(d-d0*(y-p)**k)==0]
        assert len(poles)==1
        e=1-poles[0]
        t=e+i
        # Branch continuous through y=1, including for pole 2.
        if k==1:
            val=e*S.pi/2
        else:
            val=2*S.im(t**(1-k))/(1-k)
        ans+=n*val/d0
    return S.simplify(ans)

def parts(H,P):
    assert S.simplify(P.diff(y)-H)==0
    j=integral((Z0+S.log(y)/4)*H+P/(4*y))
    return S.simplify(j-S.im(S.log(1+i)*P.subs(y,1+i))/2)

I=parts(y**(-3),-1/(2*y*y))
J=parts((2-y)**(-3),1/(2*(2-y)**2))
w0=[S.expand(-I-J), S.expand(I-J)]
assert S.simplify(w0[0]-Q(7,15)-S.log(2)/8-3*S.pi/128)==0
assert S.simplify(w0[1]-Q(1,30)-3*S.pi/128)==0
print("Wald finite GB, CS:",*w0)
for sign,z in [(-1,2-y),(1,y)]:
    assert integral(1/(2*z**3))==Q(1,4)
    assert integral((1+3*(y-1)-3/z)/(2*z**3))==sign*Q(3,4)
print("Wald log total/difference (constant, linear): 1/4, -3/4 and 1/4, 3/4")

# The weighted angular average is the first sine coefficient. Its
# Stieltjes transform at t>0 is 2*(sqrt((1+t)/t)-1).
H=Z0.diff(y,2).subs(y,p)
F=Q(1,4)-w*H
M=2*(S.sqrt((1+t)/t)-1)
def average(g):
    g=S.factor(g)
    a,b=S.fraction(g)
    f=S.cancel(a.expand().subs(x**2,y-1)/b.expand().subs(x**2,y-1))
    assert not f.has(x)
    v=0
    for term in S.Add.make_args(S.apart(f,y)):
        a,b=S.fraction(term)
        n=S.degree(b,y)
        c=S.Poly(b,y).LC()
        assert not a.has(y) and S.expand(b-c*y**n)==0 and n>0
        v+=a/c*(-1)**(n-1)*M.diff(t,n-1).subs(t,1)/S.factorial(n-1)
    return S.simplify(v)
g1=average(S.re(p**-3)*S.re(F))
g2=average(S.im(p**-3)*S.im(F))
print("first sine projection GB, CS and sum:",g1,g2,g1+g2)
assert g1+g2==259*S.sqrt(2)/256

# The optical equation, forcing sign, kernel and barriers.
r,T,d=S.symbols("r T d",positive=True)
def ode(f):
    return S.cancel(f.diff(r,2)+2*r*f.diff(r)/(r*r+d)+4*d*f/(r*r+d)**2)
K=(T-r)*(r*T+d)/(r*r+d)
for f in [K,(r*r-d)/(r*r+d),r/(r*r+d)]:
    assert ode(f)==0
assert K.subs(T,r)==0 and S.cancel(K.diff(r).subs(T,r)+1)==0
D=R+s
def L(f,k):
    return (R*R-s*s)*f.diff(R,2)+k*R*f.diff(R)
assert S.cancel(-L(S.log(1+1/D),3)-(2*R+s+(R+2*s)*D)/(D*(1+D)**2))==0
ell=3-S.log(D)
assert S.cancel(-L(ell**2,2)-2*ell+2*(R-s)/D)==0

# E and D from their separate analytic expressions through order two.
g=S.Catalan
ell=S.Symbol('log_s')
l0=ell+S.log(2)/2
h=1+s
q=S.sqrt(1-s**2)
theta=S.pi/2-s
I=-g-s*(l0-1)+s*s/4
l=l0-s/2+s*s/4
E=((4+4*s-s*s)/(64*h*q**8)-s*(s-1)**2*(s+3)*theta/(32*h*q**9)
   +s*(5-2*s*s)*l/(32*q**10)-3*I/(32*q**11))
D=((-9+1501*s+848*s*s)/(6720*h*q**4)+(1-12*s*s)*theta/(40*q**5)
   +5*s*l/(20*q**6))
E,D=[S.expand(f.series(s,0,3).removeO()) for f in (E,D)]
print("E:",S.collect(E,s))
print("D:",S.collect(D,s))
assert E.coeff(s,2).coeff(ell)==0 and D.coeff(s,2).coeff(ell)==0
E0=(2+3*g)/32
assert E.coeff(s,0)==E0
assert S.simplify(E.coeff(s,1)-ell/4+Q(3,32)-S.log(2)/8+3*S.pi/64)==0
assert D.coeff(s,1).coeff(ell)==Q(1,4)
Egb,Ecs=S.expand((E+D)/2),S.expand((E-D)/2)
assert Ecs.coeff(s,1)==-Q(493,3360)-3*S.pi/128
for j,F in enumerate([Egb,Ecs]):
    A=S.expand(h*F/s-w0[j]-(ell/4 if j==0 else -3*s*ell/4))
    assert S.simplify(A.coeff(s,0)-F.coeff(s,0)+(Q(139,336),Q(121,672))[j]+3*S.pi/64)==0
    assert A.coeff(s,1).coeff(ell)==Q(1+2*j,4)

# Solve the horizon identity for the mass in the strip gauge.
E,Ep,mu,W,J=S.symbols("E Ep mu W I")
Kmj=((1-s+s*s)*E-s*(1-s*s)*Ep)/(2*s*s)
Kseed=Kmj+mu*(2-2*s-s*s)/s**2
Aseed=h*(E+4*mu)/s-W
eq=J-2*Kseed-Aseed/h
answer=(s*s*(J+W/h)-(1+s*s)*E+s*(1-s*s)*Ep)/(2*(2-s*s))
assert S.cancel(eq.subs(mu,answer))==0
print("optical Green kernel, barriers, thermodynamic coefficients, mass formula PASS")
