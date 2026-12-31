"""Independent exact weak-spin check of the two channels.

Run next to thermo_bracket.py using Python 3.9+ (standard library).
The left side uses the differential equation expanded at q=0 in
powers of 1/r. The right side expands the two final formulas in t.
"""
from functools import lru_cache
from fractions import Fraction as R
from math import comb
from thermo_bracket import angular, b

N = 24


def binom(n,j):
    # Coefficient in (1+x)^n for any integer n and natural j.
    return comb(n,j) if n >= 0 else (-1)**j*comb(j-1-n,j)


def source(k,ell):
    # Real part for even k, imaginary for odd k.
    return 3*(-1)**((k+1)//2)*b(k)*angular(k,ell)


@lru_cache(None)
def radial(k,ell):
    # A_0 U_k = F_k + partial_r^2 U_{k-2}, U=-Z.
    rhs = {k+4:source(k,ell)}
    if k-2 >= ell:
        for i,c in radial(k-2,ell).items():
            rhs[i+2] = rhs.get(i+2,0)+i*(i+1)*c
    out = {}
    for i in range(k+3,ell,-1):
        out[i] = rhs.pop(i+1,R(0))/(2*i*i)
        rhs[i] = rhs.get(i,0)-(ell*(ell+1)-i*(i-1))*out[i]
    assert all(c==0 for c in rhs.values())
    return out


def pde(parity,local=False):
    # [q^i] F times [q^j] U times the moving lower limit h(q).
    # In the variable t, q=2t/(1+t^2) and h=2/(1+t^2).
    out = [R(0)]*(N+1)
    for i in range(parity,N+1,2):
        for j in range(parity,N+1-i,2):
            k = i+j
            for ell in range(parity,min(i,j)+1,2):
                g = R(2,2*ell+1)*source(i,ell)
                if local:
                    # W_loc/pi = 2h int Re(conj(U) Gamma^{-3}) dx at r=h.
                    g *= R(2*comb(i+2,2),3*b(i))
                for n,c in radial(j,ell).items():
                    # Integral of r^(-4-i-n) from h to infinity.
                    a = 3+i+n
                    if local:
                        a -= 1
                        val = g*c*R(2**k,2**a)
                    else:
                        val = g*c*R(2**k,a*2**a)
                    for d in range((N-k)//2+1):
                        out[k+2*d] += val*binom(a-k,d)
    return out


def formula(total):
    # Each tuple is (polynomial in s, denominator, power of h, power of q,
    # elementary function). Polynomials ordered from lowest degree up.
    if total:
        terms = [
            ([4,4,-1,-18,13,13,-12,-4,4],64,1,8,'unit'),
            ([0,-3,5,-1,-1],32,1,9,'angle'),
            ([0,5,0,-2],32,0,10,'log'),
            ([-3],32,0,11,'integral')]
    else:
        terms = [
            ([-9,1501,848,-3228,-1620,1080],6720,1,4,'unit'),
            ([1,0,-12,0,16],40,0,5,'angle'),
            ([0,5,0,-20,0,16],20,0,6,'log')]
    elementary = {name:{} for name in ['unit','angle','log','integral']}
    elementary['unit'][0] = 1
    for j in range((N+11)//2+1):
        elementary['angle'][2*j+1] = R(2*(-1)**j,2*j+1)
        if j:
            elementary['log'][2*j] = R((-1)**j-2,2*j)
            g = sum((-1)**(j-r)*elementary['log'][2*r] for r in range(1,j+1))
            elementary['integral'][2*j+1] = 2*g/(2*j+1)
    out = {j:R(0) for j in range(-11,N+1)}
    for poly,den,e,k,name in terms:
        for j,c in enumerate(poly):
            assert k+e-j >= 0
            for a in range(j+1):
                for b0 in range(k+e-j+1):
                    pref = R(c*(-1)**a*comb(j,a)*comb(k+e-j,b0),den*2**(k+e))
                    for f,g in elementary[name].items():
                        d = 2*(a+b0)-k+f
                        if d <= N:
                            out[d] += pref*g
    assert all(out[i]==0 for i in range(-11,0))
    return [out[i] for i in range(N+1)]


def in_q(tcoefs):
    # Triangular change of variables from t to q.
    out = []
    for i,c in enumerate(tcoefs):
        out.append((c-sum(out[k]*2**k*binom(-k,(i-k)//2)
                          for k in range(i%2,i,2)))/2**i)
    return out


if __name__ == '__main__':
    gb,cs = pde(0),pde(1)
    assert gb[0] == R(73,3840) and cs[0] == 0
    e,d = formula(True),formula(False)
    for i in range(N+1):
        assert (gb[i]+cs[i],gb[i]-cs[i]) == (e[i],d[i]),i
    print('Exact equality through t^%d, hence q^%d, in both channels.'%(N,N))
    print('Last coefficients in t (not q): GB',gb[-1],', CS',cs[-1])

    loc = in_q([x+y for x,y in zip(pde(0,True),pde(1,True))])
    # h/s = 2/(1-t^2), in units m=1.
    ent = in_q([2*sum(e[i::-2]) for i in range(N+1)])
    area = [4*(x-y) for x,y in zip(ent,loc)]
    assert [64*c for c in area[:7:2]] == [
        -R(98,5),-R(3959,560),-R(262877,100800),-R(7842301,31046400)]
    assert [256*c for c in loc[:7:2]] == [
        R(88,3),R(349,30),R(27751,4200),R(580801,141120)]
    assert [64*c for c in ent[:7:2]] == [
        R(73,30),R(7667,6720),R(403147,403200),R(271959,281600)]
    print('Area, four times local Wald, entropy match Cano and Ruiperez (59), (62), (63).')
