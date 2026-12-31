"""Reproduce the finite-step diagnostic for the area and Wald entropy in Sec. S4.3."""
from argparse import ArgumentParser
import csv
from decimal import Decimal
from fractions import Fraction
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
REFS = ROOT.parent / "refs"
RESULTS = ROOT / "results"
FIELDS = ROOT / "audit" / "data"
LD = np.longdouble


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (RESULTS / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def indexed(rows):
    return {(r["q"], r["sector"]): r for r in rows}


def half_unit(value):
    return LD(str(Decimal(10)**Decimal(value).as_tuple().exponent / 2))


def ball(value):
    return [Fraction(item) for item in value.strip("[]").split(" +/- ")]


def overlap(x, y):
    (a, r), (b, s) = ball(x), ball(y)
    return abs(a - b) <= r + s


def center(x):
    return LD(x.strip("[]").split()[0])


def rebuild():
    # Keep the original table data and main-paper metric routines read-only.
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONUTF8="1")
    env.pop("PYTHONOPTIMIZE", None)
    for folder, name in [("independent", "bounds"), ("audit", "grid")]:
        print("Recomputing", name, flush=True)
        with (RESULTS / (name + ".txt")).open("w") as log:
            subprocess.run([sys.executable, "-B", name + ".py"], cwd=ROOT / folder,
                           stdout=log, stderr=subprocess.STDOUT, env=env, check=True)


def operators(q, coef, order=80):
    """Use x = cos(theta) on one hemisphere and the full area normalization."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = (nodes + 1) / 2
    w = LD(weights / 2) * 8 * np.pi * (1 + np.sqrt(1 - q*q))
    basis = np.polynomial.chebyshev.chebvander(2*x*x-1, len(coef)-1)
    mg, dg, mc, dc, mx, dx = LD((basis @ coef).T)
    taylor = np.array([w @ mg, w @ mc, w @ (mx - dg*dc)])
    # Analytic epsilon^2 bias for the two pure derivatives.
    b0 = np.array([w @ (mg*(dg*dg+dc*dc)/2 + mc*dg*dc),
                   w @ (mc*(dg*dg+dc*dc)/2 + mg*dg*dc)])
    bx = -np.array([w @ (dx*dc), w @ (dx*dg)])

    def difference(step, mixed=True, single=False):
        e = LD(step)

        def area(u, v):
            m = e*(u*mg + v*mc) + e*e*u*v*mx*mixed
            d = e*(u*dg + v*dc) + e*e*u*v*dx*mixed
            z = 2*m + m*m - d*d
            # Rationalized square root, subtracting the constant Kerr term.
            assert np.min(1 + z) > 0
            return w @ (z / (1 + np.sqrt(1 + z)))

        if single:
            return np.array([(area(1, 0) - area(-1, 0))/(2*e),
                             (area(0, 1) - area(0, -1))/(2*e)])
        pp, pm, mp, mm = [area(i, j) for i in (1, -1) for j in (1, -1)]
        return np.array([(pp + pm - mp - mm)/(4*e), (pp - pm + mp - mm)/(4*e),
                         (pp - pm - mp + mm)/(4*e*e)])

    return taylor, b0, bx, difference


def run():
    data = indexed(r for r in table(ROOT / "independent" / "bounds.csv") if r["M"] == "170")
    printed = indexed(table(REFS / "printed.csv"))
    analytic = indexed(table(ROOT.parent / "lab" / "axis" / "results" / "balls.csv"))
    assert set(analytic) == set(data) == set(printed) and len(printed) == 18
    table_ii = {r["q"]: r for r in table(ROOT / "inputs" / "table_II.csv")}
    mesh, values, tests, validation = [], [], [], []
    for j in range(1, 10):
        q = j / 10
        grids = [(24, 12), (30, 16)]
        if j >= 8:
            grids += [(36, 19), (42, 21)]
        for n, ell in grids:
            with np.load(FIELDS / f"mix_{j}_{n}_{ell}.npz") as arr:
                a, b0, bx, fd = operators(q, arr["coef"])
            f = fd(0.001)
            mesh.append(dict(q=q, n=n, l=ell, A_G=a[0], A_C=a[1], A_GC=a[2],
                             A_G_fd=f[0], A_C_fd=f[1], A_GC_fd=f[2]))
            if n >= 36:
                row = table_ii[str(q)]
                target = row["RA50"]
                validation.append(dict(q=q, n=n, l=ell, RA30=row["RA30"], RA50=target,
                                       Taylor=a[2], FD_1e_4=fd(0.0001)[2], FD_1e_3=f[2]))
                assert abs(f[2] - LD(target)) < half_unit(target)
                assert abs(a[2] - LD(target)) > half_unit(target)
                assert abs(fd(0.0001)[2] - LD(target)) > half_unit(target)
        if j >= 8:
            for name in ("A_GC", "A_GC_fd"):
                assert abs(mesh[-1][name] - mesh[-2][name]) < 1.e-6
        # The finest available solution at each spin is used below.
        modes = dict(Taylor=a, single=fd(0.001, single=True),
                     no_mixed=fd(0.001, mixed=False), FD_1e_4=fd(0.0001),
                     FD_5e_4=fd(0.0005), FD_1e_3=f, FD_2e_3=fd(0.002),
                     Richardson=(4*fd(0.0005) - f)/3)
        for k, sector in enumerate(("GB", "CS")):
            key = (str(q), sector)
            row, ref, original = data[key], printed[key], analytic[key]
            for i, t in (("S","S"), ("A","A"), ("S_local","W")):
                assert overlap(row[i], original[t])
            a0, s0, w = [center(row[t]) for t in ("A", "S", "S_local")]
            assert abs(a[k] - a0) < 1.e-8
            values.append(dict(q=q, sector=sector, A0=a0, S0=s0, W=w, Ap=ref["A"], Sp=ref["S"],
                               A1=f[k], S1=w + f[k]/4, B_without_X=b0[k], B_from_X=bx[k],
                               bias_remainder=f[k] - a[k] - 1.e-6*(b0[k] + bx[k]),
                               Richardson_error=modes["Richardson"][k] - a0))
            for quantity, factor, local in (("A", 1, 0), ("S", 0.25, w)):
                val, tol = LD(ref[quantity]), half_unit(ref[quantity])
                rec = dict(q=q, sector=sector, quantity=quantity, printed=ref[quantity], half=tol)
                for name, result in modes.items():
                    rec[name] = int(abs(result[k]*factor + local - val) < tol)
                tests.append(rec)
    for name, rows in (("mesh", mesh), ("values", values), ("rounding", tests), ("table_II", validation)):
        write(name + ".csv", rows)
    assert len(mesh) == 22 and len(tests) == 36 and len(validation) == 4
    print("Scalar and analytic A, S and W enclosures overlap for all 18 cases.")
    for name in modes:
        misses = [(t["q"], t["sector"], t["quantity"]) for t in tests if t[name] == 0]
        print(name, "matches", len(tests) - len(misses), "of 36. Outside", misses)
        if name == "FD_1e_3":
            assert not misses
        elif name != "FD_2e_3":
            assert set(misses) == {(0.8,"GB","S"), (0.9,"GB","S"),
                                   (0.9,"GB","A"), (0.9,"CS","A")}
    for row in validation:
        if row["n"] == 42:
            print("Table II, q =", row["q"], "Taylor %.10f  FD %.10f  RA50 %s" %
                  (row["Taylor"], row["FD_1e_3"], row["RA50"]))
    for col in ("Richardson_error", "bias_remainder"):
        err = max(abs(v[col]) for v in values)
        print("Maximum absolute", col, "%.10g" % err)
        assert err < 5.e-8


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    p = ArgumentParser(description=__doc__)
    p.add_argument("--rebuild", action="store_true", help="recompute the fields and scalar integrals first")
    opts = p.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if opts.rebuild:
        rebuild()
    run()
