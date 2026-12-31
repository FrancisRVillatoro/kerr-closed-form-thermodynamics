# Independent residual certificate in the normalization of Rout and Altschul

Run from the directory containing this file.

    python -m pip install python-flint==0.9.0
    python -B bounds.py

The run writes bounds.csv. It needs no tabulated thermodynamic values, metric solutions or formulas for the Kerr energy integrals. The printed intervals include rounding of the output. The checks at M=90,130,170 use M for the final polynomial degree. The **black hole mass is always one**. The spin q is the dimensionless spin in [0,1). Columns S, S_local, A are coefficients of the single-field coupling **squared**. The residual column encloses a bound on the absolute PDE residual divided by \(t^2\).

## Physical input and overall factors

Use Eqs. (1), (5), (6), (7) and (23) of [Rout and Altschul, arXiv:2611.04945v1](https://arxiv.org/abs/2611.04945v1). Hold the physical ADM charges and asymptotic scalar constants fixed. In one sector let \(\Phi=\alpha\psi+O(\alpha^3)\) and denote the corresponding quadratic curvature invariant by \(I\). Take
\(s=\sqrt{1-q^2}\), \(h=1+s\), \(x=\cos\theta\), \(\Gamma=r+iqx\), \(\Sigma=\Gamma\bar\Gamma\) and \(\Delta=r^2-2r+q^2\).
Use the real part for GB and the imaginary part for CS, with the simultaneous choice of orientation for the CS source and the dual in the entropy. Then
\[
  [-\partial_r\Delta\partial_r-\partial_x(1-x^2)\partial_x]\psi
  = F,\qquad
  F=48\Sigma\, [\Gamma^{-6}]_i.
\]
Here the derivatives act on all factors to the right. Set \(H=[(h+iqx)^{-3}]_i\). For the coefficients of \(\alpha^2\), the two required pairings are
\[
 S = \frac{\beta}{16}\int_h^\infty\!\int_{-1}^1\psi F\,dx\,dr,\quad
 W=S_{\rm local}=8\pi h\int_{-1}^1\psi(h,x)H(x)\,dx,\quad
 A=4(S-W),\quad \beta=4\pi h/s.
\]

One derivation of the first formula uses the coupling variation at fixed M and J in the stationary first law. At fixed background generator \(\chi\), integrating the local Noether identity from the bifurcation sphere to infinity gives
\[
 \delta M-\Omega\delta J-T\delta S_{\rm full}
 =-\delta\alpha \int_{\cal S} i_\chi(\epsilon\,\Phi I)/(16\pi).
\]
There are no scalar work terms at fixed asymptotic constants. To lowest nonzero order, \(i_\chi\epsilon\) pulls back to \(\Sigma\,dr\,dx\,d\varphi\) with the positive orientation, so the azimuthal integral gives \(2\pi/(16\pi)=1/8\). The derivative of the correction \(\alpha^2 S\) contributes \(2\alpha S\), giving the factor \(\beta/16\) above. Equivalently one can evaluate the on-shell scalar quadratic functional at fixed temperature and angular velocity, then change to fixed charges by stationarity. This check is conditional on the usual stationary thermodynamic identification. It does not prove existence of a differentiable family of black holes or independently invert the Einstein operator.

For the local term the Kerr horizon surface measure is \(2h\,dx\,d\varphi\), its intrinsic scalar curvature is \(4\Re(\Gamma_+^{-3})\), and the dual binormal contraction is \(-8\Im(\Gamma_+^{-3})\) when the Pontryagin invariant is \(48\Im(\Gamma^{-6})\). Reversing the orientation changes both CS factors, leaving their product invariant. The GB term uses \(1/2\), the CS term \(-1/4\) in (23), giving the same multiplier in both sectors. No topological constant is added. At zero spin, the regular decaying GB solution is \(2/r+2/r^2+8/(3r^3)\), yielding \(S=73\pi/30\), \(W=22\pi/3\), \(A=-98\pi/5\). The CS field vanishes.

## A triangularly truncated power expansion and tridiagonal solve

Set \(t=h/r\), \(b=q/h\), \(p=b^2\). The positive operator becomes
\[
 {\cal L}=-t^2\partial_t[(1-t)(1-pt)\partial_t]-\partial_x[(1-x^2)\partial_x].
\]
The two complex sources before selecting a sector are
\[
 F_{\mathbb C}=\frac{48t^4}{h^4}\frac{1-ibtx}{(1+ibtx)^5},
 \qquad H_{\mathbb C}=h^{-3}(1+ibx)^{-3}.
\]
In powers of \(-ibtx\) and \(-ibx\), the coefficient sequences are
\(f_n=(n+1)(n+2)^2(n+3)/12\),
\(g_n=(n+1)(n+2)/2\).
Retain \(0\le n\le N=M-3\) and expand each \(x^n\) exactly in Legendre polynomials with coefficients \((2l+1)n!/[(n-l)!!(n+l+1)!!]\) for admissible parity.

Write \(u_l=\sum_{k=l+1}^M a_{lk}t^k\). The exact action on one monomial is
\[
 {\cal L}_l t^k=[l(l+1)-k(k-1)]t^k
     +(1+p)k^2t^{k+1}-pk(k+1)t^{k+2}.
\]
Match all coefficients through degree \(M+1\). This gives a tridiagonal system solved by elimination with positive pivot checks using Arb balls. The approximate field \(u=\sum_l u_l P_l\) vanishes at infinity and is regular at the axis and horizon. Its residual against the polynomial source has just one radial power, \(-pM(M+1)t^{M+2}\sum_l a_{lM}P_l(x)\). This fact, rather than a convergence fit or agreement between resolutions, is used for the error bound.

## Controlling the omitted terms

For either sequence \(w=f,g\), the ratio \(w_{n+1}/w_n\) decreases. The absolute tail starting at \(m=N+1\) is at most \(w_m b^m/(1-bw_{m+1}/w_m)\) when the denominator is positive, as checked at run time. Multiply by \(F_0=48/h^4\) or \(H_0=1/h^3\), respectively, and call the results \(D_F,D_H\). Then
\[
 |F-F_N|\le D_F t^4,\qquad |H-H_N|\le D_H,\qquad
 |{\cal L}u-F|\le R t^2,\quad R=D_F+pM(M+1)\sum_l |a_{lM}|.
\]
As \({\cal L}t=(1+p-2pt)t^2\ge(1-p)t^2\), comparison gives
\[
 |u-\psi|\le e t,\quad e=R/(1-p),\quad |u|\le U t,\quad U=F_0/(1-p)+e .
\]
Indeed the supersolutions \(et\pm(u-\psi)\) satisfy the same decay and regular endpoint conditions. A negative minimum away from \(t=0\) is impossible after adding \(\epsilon t\), since the operator is then strictly positive there. At a minimum on a degenerate finite edge, the surviving first derivative term is nonpositive by the one-sided derivative sign. This works at the corners as well. Let \(\epsilon\downarrow0\). The bound on \(\psi\) uses \(|F|\le F_0t^4\). Also \(|H|\le H_0\).

Compute the two polynomial integrals exactly up to outward arithmetic rounding, using Legendre orthogonality and \(dr=-h\,dt/t^2\). The absolute errors on the integrals before their prefactors are bounded by
\[
 \frac h2(eF_0+UD_F), \qquad 2(eH_0+UD_H).
\]
The first factor results from \(2\int_0^1t^3dt=1/2\). Widen the two balls by these amounts and combine them linearly. This controls local scalar truncation, omitted modes and arithmetic, conditional on the stated field equations and thermodynamic identities. The calculation does not diagnose the internal origin of an error in a different pipeline.

