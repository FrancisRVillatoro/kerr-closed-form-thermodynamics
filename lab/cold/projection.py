"""Independent rational integration for the two determinant projections."""
import sympy as sp
x,t,z=sp.symbols('x t z',real=True)
y=1+sp.I*x
p=y**(-3)
b=sp.Rational(1,4)+(1-x**2)*(-1/(4*y**2)-1/(4*y**3)+3/(4*y**4)+3/y**5)
fg=sp.cancel(sp.re(p)*sp.re(b))
fc=sp.cancel(sp.im(p)*sp.im(b))
assert sp.cancel(fg+fc+(x**6-6*x**4+27*x**2-14)/(4*(1+x**2)**5))==0
gammas=[]
for ch,f in [('GB',fg),('CS',fc)]:
    # Transform the weighted integral over [-1,1] into a rational integral on R.
    assert sp.cancel(f.subs(x,-x)-f)==0
    rational=sp.cancel(f.subs(x,t/sp.sqrt(1+t**2))/(1+t**2)**2)
    poly=sp.Poly(sp.cancel(8*rational.subs(t**2,(1/z-1)/2)),z)
    assert poly.degree()==8 and poly.nth(1)==poly.nth(0)==0
    coeffs=[poly.nth(n) for n in range(2,9)]
    ans=sp.sqrt(2)*sum(c*sp.binomial(2*n-2,n-1)/4**(n-1) for n,c in enumerate(coeffs,2))/8
    print(ch,coeffs,ans)
    gammas.append(ans)
assert gammas == [1097*sp.sqrt(2)/2048,975*sp.sqrt(2)/2048]
assert sum(gammas)==259*sp.sqrt(2)/256
print("Sum",sum(gammas))

