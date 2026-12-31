# Programs for "Closed-form corrections to Kerr black hole thermodynamics in heterotic, scalar Gauss-Bonnet, and dynamical Chern-Simons gravity"

Francisco R. Villatoro, Escuela de Ingenierías Industriales, Universidad de Málaga (frvillatoro@uma.es)

This repository contains the programs that generate the figures and numerical tables of the article and carry out the checks described in the article and in its Supplemental Material. It also contains the values transcribed from the tables of Rout and Altschul, arXiv:2611.04945v1, that enter the comparison of Sec. VI B. The results of the programs are not stored here. Every program writes its results when it is run.

## Contents

| Path | Purpose |
|---|---|
| `make_figures.py` | Figs. 1-6 of the article (twelve PDF panels), Table I and the numerical values quoted in the text. It uses the closed forms (21)-(25) of the energies of the clouds, the formula (14) for the clouds on the horizon and the integral representation (13), and compares these representations with each other before plotting |
| `reproduce.py` | Runs `lab/run.py`, `extra/ritz.py`, `extra/verify.py` and `coupling_step/check.py --rebuild` in this order |
| `lab/thermo/checks/` | Integral representation and evaluation of the energies (Sec. II D and Appendix B: `prescription.py`, `transport.py`, `parity.py`), thermodynamics in the three ensembles (Sec. IV: `ensembles.py`), independent quadratures of the energies and of the local Wald term with the Hamiltonian identity (Sec. IV E and Appendix C, Tables S1 and S2: `hamiltonian.py`), slow-rotation expansion through spin degree 24 (Sec. S1 A: `thermo_series.py`) and rational enclosures at q = 3/5 (Sec. S1 C, Tables S3 and S4: `thermo_bracket.py`) |
| `lab/axis/` | Spectral solution of the metric equations at arbitrary spin (Sec. IV F, Appendix D and Sec. S5), with the comparison of the two twist spaces, the off-grid Ricci and Wald tests and the stress tests. `plot.py` draws Fig. S1 |
| `lab/cold/` | Approach to extremality (Sec. V, Appendix E and Sec. S4): exact near-extremal expansions (`exact.py`), focusing of the principal null congruence and displacement of its zero (Sec. V E: `optics.py`), determinant projections and seed mass (`projection.py`, `seed.py`, `finite.py`) and finite limits at fixed temperature and angular velocity in the normalization of Lam, Horowitz, and Yunes (Sec. V B: `potentials.py`) |
| `lab/audit/` | Independent checks: static and linear-in-spin metric (Sec. VI A and Sec. S2: `static.py`, `axialcheck.py`), comparison of energies in the construction of the metric (Appendix D and Sec. S3: `inverse.py`, `sharp.py`), charge transformations and near-extremal coefficients (`coefficients.py`), subtracted determinant integrals (`finite_independent.py`), Tables VII and VIII of Rout and Altschul (`potentials.py`) and further symbolic checks of the metric construction with an independent rational comparison with the printed values of Rout and Altschul (`independent.py`) |
| `lab/tables.py` | Tables S1, S2 and S6, and the numerical metric values that reproduce the sums over the two sectors in Table I at q = 0.5, 0.9 and 0.99 |
| `lab/figures.py` | Independent evaluation of the energies, of the entropy shift at fixed mass and angular momentum and of the displacement of the zero of the focusing term, drawn in two diagnostic plots. It checks the displacement against its analytic limit |
| `lab/run.py` | Runs the programs of `lab/` in order |
| `extra/ritz.py` | Ritz discretization of the scalar equation, Sec. S1 D and Table S5 |
| `extra/verify.py` | Checks of the printed values, the interval comparisons and the collocation and Ritz data after a complete run |
| `coupling_step/` | Diagnostic of the four differences from the tables of Rout and Altschul discussed in Sec. VI B. Its results are not used in the article (see `coupling_step/README.md`) |
| `refs/printed.csv` | Pure-sector columns of Tables VII-X of Rout and Altschul, arXiv:2611.04945v1, transcribed with their trailing zeros |
| `coupling_step/inputs/table_II.csv` | Mixed-area entries of Table II of the same reference |

## Requirements

Python 3 with NumPy, SciPy, SymPy, mpmath, python-flint and Matplotlib. The programs in `lab/`, `extra/` and `coupling_step/` were run with CPython 3.12.16 on Linux and the versions pinned in `requirements.txt`. `make_figures.py` was run with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.3.0, SymPy 1.14.0 and Matplotlib 3.11.2. The programs do not fetch network data.

## Usage

```
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B reproduce.py --workers 3
mkdir -p figures
.venv/bin/python -B make_figures.py figures
.venv/bin/python -B make_figures.py . report_numbers
```

`reproduce.py` writes the results and logs next to each program. The summaries are in `lab/verification.txt`, `lab/axis/log.txt`, `lab/thermo/results/verification.txt`, `extra/verify.txt` and `coupling_step/results/check.txt`. A failed check stops the run. Use `--workers 1` if memory is limited, and do not run Python with `-O`, because many checks are assertions. The driver fixes single-thread BLAS for each worker and a noninteractive plotting backend. The near-extremal limits compared with Lam, Horowitz, and Yunes can be obtained on their own with `.venv/bin/python -B lab/cold/potentials.py`.

`make_figures.py figures` writes the twelve panels of Figs. 1-6 to the folder `figures`. With the argument `report_numbers` it prints Table I and the numerical values quoted in the text instead.

## Conventions

Each coefficient multiplies a power of the coupling, without a factorial. The spin is q = J/M^2 >= 0 and s = sqrt(1 - q^2). The numerical comparisons supplement the analytic derivations, and a floating-point residual is not an interval bound. Runtime, order of completion, condition number estimates and the last digits of the numerical output may vary with the platform and the linear algebra library. Some configurations in `lab/axis` deliberately test poor resolution or altered inputs, and a large residual in such a stress test is expected. The charges and radial functions computed in `lab/cold` use the single-sector normalization of Lam, Horowitz, and Yunes, Phys. Rev. D 114, 104044 (2026), with unit mass. In the convention of Rout and Altschul the coefficients are 64 times those of the corresponding sector at unit mass.

Comments and messages in some programs refer to an earlier numbering of the manuscript. Sec. S4.3 in `coupling_step/check.py` is the diagnostic described above, Section 8 in `lab/tables.py` corresponds to Secs. IV F and VI B, I.1B in `lab/audit/inverse.py` to Sec. S3 B and I.1C in `lab/thermo/checks/thermo_bracket.py` to Sec. S1 C. The references to Appendix D in `lab/audit/inverse.py` and `lab/audit/sharp.py` agree with the article.

The use of AI assistance in the derivations, the programs and the checks is described in the article. `SHA256SUMS` lists the checksums of the files of this archive.

## Citation

If you use these programs, please cite the article, F. R. Villatoro, "Closed-form corrections to Kerr black hole thermodynamics in heterotic, scalar Gauss-Bonnet, and dynamical Chern-Simons gravity", submitted to Phys. Rev. D (2026), and this archive (see `CITATION.cff`).

## License

MIT License (see `LICENSE`).
