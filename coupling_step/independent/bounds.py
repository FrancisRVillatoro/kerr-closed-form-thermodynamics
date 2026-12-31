"""Independent fixed-(M,J) area and entropy enclosures for arXiv:2611.04945v1.

Use CPython 3.12 and python-flint 0.9.0. No data input from the Kerr project.
"""
from pathlib import Path
import csv
from flint import arb as B, ctx

def angular(l, N, c0):
    # Coefficient of P_l in x^n, for n=l,l+2,...,N
    c = c0
    for n in range(l,N+1,2):
        yield n,c
        c = c*((n+1)*(n+2))/((n+2-l)*(n+l+3))

def solve(l, M, p, F):
    # Rows indexed by k+1, pivots in column k
    d = {}; z={}
    for k in range(l+1,M+1):
        diag=(1+p)*(k*k)
        rhs = F.get(k+1,B(0))
        if k>l+1:
            mult = -p*(k*(k-1))/d[k-1]
            diag -= mult*(l*(l+1)-(k-1)*k)
            rhs -= mult*z[k-1]
        assert diag>0
        d[k]=diag; z[k]=rhs
    a = {M:z[M]/d[M]}
    for k in range(M-1,l,-1):
        a[k]=(z[k]-(l*(l+1)-k*(k+1))*a[k+1])/d[k]
    # Explicit coefficient identities. Only the highest residual remains.
    for k in range(l+1,M+1):
        r=((1+p)*(k*k)*a[k]+(l*(l+1)-k*(k+1))*a.get(k+1,B(0))
           -p*((k-1)*k)*a.get(k-1,B(0)) - F.get(k+1,B(0)))
        assert r.contains(0)
    return a

def force(n):
    return ((n+1)*(n+2)**2*(n+3))//12

def horiz(n):
    return ((n+1)*(n+2))//2

def tail(weight,N,b):
    # Upper bound on sum over n>N, dropping parity restrictions
    m=N+1
    ratio=b*weight(m+1)/weight(m)
    assert ratio < 1
    return (weight(m)*b**m/(1-ratio)).upper()

def widen(center,err):
    return center+B(0,err.abs_upper())

def enclose(q,M):
    s=(1-q*q).sqrt(); h=1+s
    b=q/h; p=b*b
    N=M-3
    F0=48/h**4; H0=1/h**3
    Ftail=F0*tail(force,N,b)
    Htail=H0*tail(horiz,N,b)
    A=[B(0),B(0)]; C=[B(0),B(0)]; R=[B(0),B(0)]
    leading=B(1)
    # Both sectors use Re, Im of the same analytic functions.
    # A simultaneous sign reversal in the CS source and binormal is immaterial.
    for l in range(N+1):
        i=l%2
        F={}; H=B(0)
        for n,c in angular(l,N,leading):
            v=c*(-1)**(n//2)*b**n
            F[n+4]=F0*force(n)*v
            H += H0*horiz(n)*v
        leading = leading*(l+1)/(2*l+1)
        a=solve(l,M,p,F)
        R[i]+=p*(M*(M+1))*abs(a[M])
        inner=sum(f*sum(ak/(k+j-1) for k,ak in a.items()) for j,f in F.items())
        A[i]+=2*h*inner/(2*l+1)
        C[i]+=2*H*sum(a.values())/(2*l+1)
    beta=4*B.pi()*h/s
    for i,sector in enumerate(("GB","CS")):
        R0=R[i].upper()+Ftail
        err=R0/(1-p)
        U=F0/(1-p)+err
        diffA=h/2*(err*F0+U*Ftail)
        diffC=2*(err*H0+U*Htail)
        S=(beta/16)*widen(A[i],diffA)
        W=(8*B.pi()*h)*widen(C[i],diffC)
        yield sector, R0, S, W, 4*(S-W)

def main():
    ctx.prec=300
    columns=['q','sector','M','residual_bound','S','S_local','A']
    rows=[]
    for q in ['0','0.1','0.2','0.3','0.4','0.5','0.6','0.7','0.8','0.9']:
        old={}
        for M in ([30] if q=='0' else [90,130,170]):
            for sector,R,S,W,A in enclose(B(q),M):
                row=[q,sector,M,R.str(8),S.str(28),W.str(28),A.str(28)]
                rows.append(row)
                print(*row)
                if sector in old:
                    assert all(v.overlaps(u) for u,v in zip(old[sector],(S,W,A)))
                old[sector]=(S,W,A)
                if q=='0':
                    # Schwarzschild has phi(r)=2/r+2/r^2+8/(3 r^3)
                    a=(S,W,A)
                    ref=(73*B.pi()/30,22*B.pi()/3,-98*B.pi()/5) if sector=='GB' else (B(0),)*3
                    assert all(u.overlaps(v) for u,v in zip(a,ref))
                if M==170:
                    assert all(v.rad()<B("1e-20") for v in (S,W,A))
    with Path(__file__).with_suffix('.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(columns)
        out.writerows(rows)

if __name__=='__main__':
    main()
