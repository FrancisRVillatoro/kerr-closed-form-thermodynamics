"""Independent quadratures for Kerr thermodynamics. All variables have m=1.
Use the Hu--Pang--Saskowski scalar for the source pairing and horizon.
Differentiate the Li--Hu--Yunes kernel before computing the curvature source.
No metric inversion, thermodynamic derivative or entropy formula enters
either bulk integral. This is floating-point verification only.
"""
import csv
from pathlib import Path
import numpy as np
import sympy as sp
from mpmath import mp

ROOT = Path(__file__).resolve().parents[1]
mp.dps = 65


def thermal(s0):
    s = mp.mpf(s0)
    if s == 1:
        return np.array([73/3840, 0.])
    q = mp.sqrt(1-s*s)
    v = mp.acos(s)
    L = mp.log(s/mp.cos(v/2))
    I = mp.clsin(2,mp.pi-2*v)/2-mp.clsin(2,mp.pi-v)
    R = 4*s**8-4*s**7-12*s**6+13*s**5+13*s**4-18*s**3-s**2+4*s+4
    E = (R/(64*(1+s)*q**8)-v*s*(s-1)**2*(s+3)/(32*(1+s)*q**9)
         +s*(5-2*s*s)*L/(32*q**10)-3*I/(32*q**11))
    P = 1080*s**5-1620*s**4-3228*s**3+848*s**2+1501*s-9
    D = (P/(6720*(1+s)*q**4)+(16*s**4-12*s*s+1)*v/(40*q**5)
         +(16*s**5-20*s**3+5*s)*L/(20*q**6))
    return np.array([float((E+D)/2),float((E-D)/2)])


def hps(r,x,a,s):
    # HPS (2.21),(2.26)-(2.28). The regular series follows from atanh.
    z = r+1j*a*x
    if a == 0:
        return -1/(8*r)-1/(8*r*r)-1/(6*r**3)+0*z
    H = r+s*z
    delta = (r-1-s)*(r-1+s)
    xi = 1-2*(1+s)*(r-1+s)*z/H**2
    f = np.empty_like(xi)
    u = np.abs(xi)<0.12
    f[u] = np.polynomial.polynomial.polyval(
        xi[u],[5*(n+1)/(2*n+5) for n in range(24)])
    t = xi[~u]
    rt = np.sqrt(t)
    f[~u] = 5/(2*t*t)*(3+t/(1-t)-3*np.arctanh(rt)/rt)
    return (-(z*z+z+1)/(4*z**3)+1/(8*(1+s)*z)+(z+1)**2/(8*H*z*z)
            +(1/(1-xi)-(2*xi+3*a*a*delta*(1-x*x)/H**2)*f/5)/(6*H**3))


def generator():
    y,x,s,m,u,t = sp.symbols("y x s m u t")
    H = (m+s+u*(2*t-1))*y+(2*s+(m-s+u)*t)*(m+s+u*((1+x)*t-1))
    v = sp.diff(1/H,m,2)
    Z = -(v/2+u*v.diff(u)/4).subs(m,1)
    return sp.lambdify([y,x,s,u,t],
        [Z,Z.diff(y),Z.diff(x),Z.diff(y,2),Z.diff(x,2),Z.diff(y,x)],
        'numpy', cse=True)


def evaluate(s0,order,kernel):
    s = float(s0)
    a = np.sqrt((1-s)*(1+s))
    h = 1+s
    omega = a/(2*h)
    temp = s/(4*np.pi*h)
    x,wx = np.polynomial.legendre.leggauss(order)
    # Integrate directly from the exterior horizon using y=z^3/(1-z).
    z,wz = (1+x)/2,wx/2
    y = (z**3/(1-z))[:,None]
    wy = (wz*z*z*(3-2*z)/(1-z)**2)[:,None]
    w=1-x*x
    r=h+y
    measure = wy*wx
    delta = y*(y+2*s)
    H = r*r+a*a
    Sigma = r*r+a*a*x*x
    L = np.sqrt(delta*w)
    gamma = r+1j*a*x
    F = 3*gamma.conjugate()/gamma**5
    bulk = hps(r,x,a,s)
    pole = hps(h,x,a,s)
    K = (h+1j*a*x)**(-3)
    # Values and Hessian from the integral representation.
    Jet = np.zeros((6,order,order),dtype=complex)
    for t,wt in zip(z**3,3*wz*z*z):
        Jet += np.array(kernel(y,x,s,1j*a,t))*wt
    scalar_res = np.max(np.abs(bulk-Jet[0]))
    rows = []
    for odd,name in enumerate(('GB','CS')):
        def take(b):
            return b.imag if odd else b.real
        Z,R,X,RR,XX,RX = take(Jet)
        # Curvature contraction Y in the Carter coframe.
        k = gamma**(-3)
        E = take(k)
        B = k.real if odd else -k.imag
        j00 = (-(r-1-r*delta/Sigma)*R-a*a*w*x*X/Sigma)/Sigma
        j33 = (r*delta*R/Sigma-(x+a*a*w*x/Sigma)*X)/Sigma
        j11 = delta*RR/Sigma-j00
        j22 = w*XX/Sigma+j33
        j03 = a*L*(r*R-x*X)/Sigma**2
        j12 = L*(RX-(a*a*x*R+r*X)/Sigma)/Sigma
        Y00 = E*(-2*j11+j22+j33)
        Y33 = E*(j00-j11+2*j22)
        Y03 = 3*B*j12+E*j03
        # The contracted measure is -Sigma Y^t_chi, no lapse singularity.
        A = 1-a*omega*w
        B0 = omega*y*(r+h)  # omega*H-a
        Ydens = (H*A*Y00-a*w*B0*Y33
                 +np.sqrt(w/delta)*(H*B0-a*delta*A)*Y03)
        source = -np.sum(measure*take(F)*take(bulk))
        gradient = np.sum(measure*(delta*R*R+w*X*X))
        local = -2*np.pi*h*np.sum(wx*take(K)*take(pole))
        curvature = np.sum(measure*Ydens)/4
        exact = thermal(s0)[odd]
        mass_balance = gradient/4 + curvature + exact/4-temp*local
        rows.append([s0,name,order,exact,source,gradient,curvature,local,
                     np.pi*h*exact/s-local,abs(source-exact),
                     abs(gradient-exact),abs(curvature+exact/2-temp*local),
                     abs(mass_balance),scalar_res])
    return rows


if __name__ == '__main__':
    kernel = generator()
    header = ('s,channel,N,E_closed,E_pairing,E_gradient,Y_integral,W_explicit,'
              'A_quarter_at_fixed_charges,pairing_error,gradient_error,'
              'Noether_error,Hamiltonian_error,scalar_error').split(',')
    rows = []
    for s0 in ['1','0.999999','0.8','0.6','0.50000001','0.5','0.49999999',
               '0.25','0.1','0.025','0.01','0.001']:
        for order in (40,80):
            rows.extend(evaluate(s0,order,kernel))
    with (ROOT/'results'/'hamiltonian.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    for n in (40,80):
        part = [r for r in rows if r[2]==n]
        errors = np.array([r[-5:] for r in part])
        print('order',n,'rows',len(part))
        for label,err in zip(header[-5:],errors.max(axis=0)):
            print(label,format(err,'.6e'))
        if n==80:
            assert errors[:,:4].max()<1e-10
            assert errors[:,4].max()<1e-8

