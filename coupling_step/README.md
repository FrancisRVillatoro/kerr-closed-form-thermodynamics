# Finite coupling steps in the horizon area comparison

This calculation tests a possible explanation of the four differences from the tabulated values of [Rout and Altschul (RA), arXiv:2611.04945v1](https://arxiv.org/abs/2611.04945v1) that are discussed in Sec. VI B of the article and listed in Table S6 of the Supplemental Material. Its results are not used in the article. All charges, spin values and printed coefficients here use the conventions of RA, with physical ADM mass one. The area is the full area.

## Running the calculation

Keep this directory alongside lab/ and refs/. From the top level, install the packages in requirements.txt and run the following command with assertions enabled.

    python -B coupling_step/check.py --rebuild

The command computes the horizon fields of all 22 grids with their diagnostic logs and the independent scalar integrals, recalculates the area and entropy coefficients, and writes four CSV files under results/. Once the fields and integrals exist, `python -B coupling_step/check.py` only recalculates the coefficients and rewrites the CSV files. The comparison also reads the analytic results in ../lab/axis/results/balls.csv, which are written by lab/run.py, so that calculation must be completed first. The top-level reproduce.py runs the command after the other checks and writes its console output to results/check.txt. The last digits may vary with BLAS and platform precision.

## Numerical experiment

RA describe finite differencing for the mixed area in Sec. IV C. The four combinations of signs in their Eqs. (F9)–(F11) refer to surface gravity. Here the use of this prescription for the area and the specific coupling step are hypotheses. No implementation or unrounded data from RA have been used.

1. With \(u=\zeta_{\rm GB}\) and \(v=\zeta_{\rm CS}\), retain terms proportional to \(u,v,uv\) in the two relative angular deformations of the Kerr horizon. Define their half sum \(m\) and half difference \(d\). For example \(m=u m_G+v m_C+uv m_X\). The coefficients written to audit/data/mix_j_n_l.npz are the columns \(m_G,d_G,m_C,d_C,m_X,d_X\) of the array coef in the Chebyshev basis with argument \(2x^2-1\), where \(x=\cos\theta\). The labels give spin \(j/10\), radial order \(n\) and angular order \(l\) per hemisphere.
2. With \(h=1+\sqrt{1-q^2}\), integrate \(8\pi h\sqrt{(1+m)^2-d^2}\) in \(x\) from zero to one by 80-point Gauss–Legendre quadrature. Its Taylor coefficients are the corresponding integrals of \(m_G,m_C,m_X-d_Gd_C\) with the same prefactor. Compare these with the centered differences at all four sign combinations of the nonlinear expression at \(u,v=\pm\delta\). Negative arguments serve as algebraic evaluations of the perturbative expression. The generated higher powers have no interpretation here as physical corrections at the omitted orders.
3. For each pure Wald coefficient, add one fourth of the area estimate to the local term evaluated at the target order. Independent scalar calculations provide this term as well as comparison values for the pure coefficients. The method, truncation estimates and assumptions appear in independent/README.md. The enclosed scalar results have a separate comparison against the archived analytic answers. The numerical mixed metric and finite-step results have empirical convergence tests.
4. Use half a unit in the last displayed digit as the comparison window for each entry of ../refs/printed.csv (RA Tables IX and X) and inputs/table_II.csv (RA Table II, mixed area). Trailing zeros matter. These windows measure agreement after rounding. The numerical uncertainties of the original calculation may be larger.

## Metric calculation at fixed mass and angular momentum

The metric computation reuses the pure-sector routines in ../lab/axis/metric/. The script audit/mixed.py forms the perturbation of each scalar equation by the opposite pure metric and solves the two inhomogeneous equations. The metric source includes the variation of the scalar stress and curvature terms, the gradient of the GB Ricci tensor entering the CS term, and subtraction of the bilinear part of Ricci evaluated on the two pure perturbations. The same linear metric operator then gives the mixed solution. The discretization follows the strip representation of the main calculation.

The function complete in audit/finish.py varies the seed mass at fixed angular momentum. For an observable with seed expansion \(Y_0+uY_G+vY_C+uvY_X\), let \(p_G,p_C\) be the negatives of the pure ADM mass corrections. The mixed coefficient before the final mass shift is

\[
Y_X+p_C Y_G'+p_G Y_C'+p_Gp_C Y_0'' .
\]

The last shift \(p_X Y_0'\) cancels the mixed correction to the ADM mass when applied to that mass. The primes are seed-mass derivatives at fixed angular momentum. The first derivatives of the pure corrections use a fourth-order centered difference of step 0.00015. This step is independent of the coupling step varied in the diagnostic.

## Reading the results

- results/values.csv gives scalar estimates A0, S0, local W, printed Ap, Sp, and A1, S1 from the four-sign prescription at 0.001. The two B columns split the leading quadratic area bias into the contribution without mixed fields and the remaining contribution. The last column subtracts A0 from the Richardson estimate at steps 0.001 and 0.0005.
- results/rounding.csv records membership of each printed interval as 1 or 0. The columns single and no_mixed use step 0.001 with the other coupling set to zero or with both couplings varied but the mixed field omitted, respectively. FD columns include the mixed field. The derivative at zero matches 32 of 36 entries. At 0.001 all 36 match in this reconstruction.
- results/mesh.csv gives all individual grids. The comparison uses the finest available grid at each spin. The pairs \((36,19)\) and \((42,21)\) at spins 0.8 and 0.9 provide the last refinement check for the mixed area. The grid sizes are specific to this discretization.
- results/table_II.csv compares these last two grids with RA's mixed-area entries at both resolutions. The step 0.001 reproduces the printed \(50\times50\) entries. At spin 0.9 the \(30\times30\) entry differs. The diagnostic cannot establish which procedure or parameters were used to produce the original tables.
