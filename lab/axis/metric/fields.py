"""Independent HPS jets and metric builds. Coefficients multiply alpha'^2, m=1."""
import numpy as np
import metric as m

class J:
    """Value, two first and three second partials in r,x."""
    __array_priority__ = 1000
    def __init__(self,a,b=0,c=0,d=0,e=0,f=0):
        self.v=(a,b,c,d,e,f)
    def __add__(self,z):
        if not isinstance(z,J): z=J(z)
        return J(*(i+j for i,j in zip(self.v,z.v)))
    __radd__=__add__
    def __neg__(self):return self*(-1)
    def __sub__(self,z):return self+(-z)
    def __rsub__(self,z):return (-self)+z
    def __mul__(self,z):
        if not isinstance(z,J):return J(*(i*z for i in self.v))
        a,b,c,d,e,f=self.v; A,B,C,D,E,F=z.v
        return J(a*A,b*A+a*B,c*A+a*C,d*A+a*D+2*b*B,
                 e*A+a*E+2*c*C,f*A+a*F+b*C+c*B)
    __rmul__=__mul__
    def chain(self,g,p,q):
        a,b,c,d,e,f=self.v
        return J(g,p*b,p*c,p*d+q*b*b,p*e+q*c*c,p*f+q*b*c)
    def inv(self):
        z=1/self.v[0]
        return self.chain(z,-z*z,2*z*z*z)
    def __truediv__(self,z):return self*(z.inv() if isinstance(z,J) else 1/z)
    def __rtruediv__(self,z):return self.inv()*z
    def __pow__(self,n):
        if n<0:return self.inv()**(-n)
        if n==0:return J(1)
        if n==1:return self
        p=self**(n//2)
        return p*p if n%2==0 else p*p*self

def f_hps(X):
    z=np.asarray(X.v[0],complex)
    tiny=abs(z)<.35
    zz=np.where(tiny,.6+0j,z)
    a=np.sqrt(zz)
    f=np.arctanh(a)/a
    w=1/(1-zz)
    df=(w-f)/(2*zz)
    ddf=(w*w-3*df)/(2*zz)
    b=3+zz*w-3*f; db=w*w-3*df; ddb=2*w**3-3*ddf
    main=[2.5*b/zz**2,2.5*(db-2*b/zz)/zz**2,
          2.5*(ddb-4*db/zz+6*b/zz**2)/zz**2]
    # At zero the removable expression has severe cancellation in its Hessian.
    q=np.where(tiny,z,0)
    A=B=C=0
    for k in range(58,1,-1):
        C=C*q+2*B; B=B*q+A; A=A*q+5*(k-1)/(2*k+1)
    return X.chain(*(np.where(tiny,u,v) for u,v in zip((A,B,C),main)))

def hps_jets(a,r,x,order=None):
    s=np.sqrt(1-a*a); b=1+s
    r=J(np.asarray(r),1); x=J(np.asarray(x),0,1)
    g=r+1j*a*x; H=r+s*g; xi=1-2*b*(r-1+s)*g/H**2
    d=(r-1-s)*(r-1+s)
    z=-(g*g+g+1)/(4*g**3)+1/(8*b*g)+(g+1)**2/(8*H*g**2)
    z+=(1/(1-xi)-(2*xi+3*a*a*d*(1-x*x)/H**2)*f_hps(xi)/5)/(6*H**3)
    return np.array(np.broadcast_arrays(*z.v))

def solve(a,n,l,sector,order):
    saved=m.scalar
    try:
        if order==0:m.scalar=hps_jets
        return m.solve_metric(a,n,l,sector,order)
    finally:
        m.scalar=saved

if __name__=='__main__':
    from independent import scalar_data
    for a in (0.,.5,.9,.99):
        for r,x in [(1+np.sqrt(1-a*a)+.0001,-.999),(2.1,.2),(3.,1.),(7.,.5)]:
            z=hps_jets(a,r,x)
            expected=scalar_data(a,r,x)
            err=np.max(abs(z-expected))
            print(a,r,x,err)
            assert err<1e-10
    print(solve(.9,28,14,'both',0)['entropy'])
