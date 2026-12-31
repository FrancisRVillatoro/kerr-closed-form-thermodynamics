"""Figures and quoted numbers of the article "Closed-form corrections to Kerr black hole
thermodynamics in heterotic, scalar Gauss-Bonnet, and dynamical Chern-Simons gravity".

Every curve is computed from the closed forms of the cloud energies E(s) and D(s),
from the closed form of the clouds on the horizon, or from the integral representation
of the first-order scalar fields.  Unit background mass and spin q = J/M^2 >= 0,
with s = sqrt(1 - q^2).

Run:  python make_figures.py [output_folder] [function names]
The script first compares the independent representations with each other and then
writes twelve single-panel PDF files (or only those of the functions named).
With the function name "report_numbers" it prints Table I and the numbers quoted
in the text instead (python make_figures.py . report_numbers).
"""
import sys
import numpy as np
import mpmath as mp
import sympy as sp
from numpy.polynomial import legendre as npleg
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
mp.mp.dps = 40

# ----------------------------------------------------------------- closed forms
def _pieces(s):
    s = mp.mpf(s); q = mp.sqrt(1 - s * s); h = 1 + s
    th = mp.acos(s)
    Ls = mp.log(s / mp.cos(th / 2))
    Is = mp.clsin(2, mp.pi - 2 * th) / 2 - mp.clsin(2, mp.pi - th)
    return s, q, h, th, Ls, Is

def E_tot(s):
    """Sum of the two cloud energies, E = E_GB + E_CS."""
    s, q, h, th, Ls, Is = _pieces(s)
    R = 4*s**8 - 4*s**7 - 12*s**6 + 13*s**5 + 13*s**4 - 18*s**3 - s**2 + 4*s + 4
    return (R / (64 * h * q**8) - s * (s - 1)**2 * (s + 3) * th / (32 * h * q**9)
            + s * (5 - 2 * s**2) * Ls / (32 * q**10) - 3 * Is / (32 * q**11))

def D_dif(s):
    """Difference of the two cloud energies, D = E_GB - E_CS."""
    s, q, h, th, Ls, Is = _pieces(s)
    P = 1080*s**5 - 1620*s**4 - 3228*s**3 + 848*s**2 + 1501*s - 9
    return (P / (6720 * h * q**4) + (16*s**4 - 12*s**2 + 1) * th / (40 * q**5)
            + (16*s**5 - 20*s**3 + 5*s) * Ls / (20 * q**6))

def E_ch(ch, s):
    """Energy of one sector ("GB", "CS") or of both ("tot")."""
    if ch == "GB":
        return (E_tot(s) + D_dif(s)) / 2
    if ch == "CS":
        return (E_tot(s) - D_dif(s)) / 2
    return E_tot(s)

def dE_ch(ch, s):
    return mp.diff(lambda z: E_ch(ch, z), mp.mpf(s))

def energy_q(ch, q):
    """E_i as a function of q, with the exact static values at q = 0."""
    q = mp.mpf(q)
    if q == 0:
        return mp.mpf(0) if ch == "CS" else mp.mpf(73) / 3840
    return E_ch(ch, mp.sqrt(1 - q * q))

E0 = (2 + 3 * mp.catalan) / 32                      # E at extremality
D0 = mp.pi / 80 - mp.mpf(3) / 2240                  # D at extremality
EBAR = {"GB": (E0 + D0) / 2, "CS": (E0 - D0) / 2, "tot": E0}

# -------------------------------------- thermodynamic coefficients at unit mass
def S2_MJ(ch, s):
    """Entropy shift at fixed M and J."""
    s = mp.mpf(s); return mp.pi * (1 + s) * E_ch(ch, s) / s

def T2_MJ(ch, s):
    """Temperature shift at fixed M and J."""
    s = mp.mpf(s); h = 1 + s
    return ((1 - s + s * s) * E_ch(ch, s) - s * (1 - s * s) * dE_ch(ch, s)) / (8 * mp.pi * s * h)

def O2_MJ(ch, s):
    """Angular-velocity shift at fixed M and J."""
    s = mp.mpf(s); h = 1 + s; q = mp.sqrt(1 - s * s)
    return q * (s * h * dE_ch(ch, s) - (1 - s) * E_ch(ch, s)) / (4 * s * h)

def T0(s):
    s = mp.mpf(s); return s / (4 * mp.pi * (1 + s))

def O0(s):
    s = mp.mpf(s); return mp.sqrt(1 - s * s) / (2 * (1 + s))

SERIES_S2 = [mp.mpf(73) / 30, mp.mpf(7667) / 6720, mp.mpf(403147) / 403200, mp.mpf(271959) / 281600]

def S2_series(q):
    """Slow-rotation series of 64 M^2 S_2 / pi through order q^6."""
    q = mp.mpf(q); return sum(c * q**(2 * k) for k, c in enumerate(SERIES_S2))

# ------------------------------------------------------ parameter kernel (sympy)
y, x, t, s_, m1, u = sp.symbols("y x t s m1 u")
Ak = m1 + s_ - u; Ck = m1 + s_ + u; tau = (1 + x) / 2
l_ = Ak + (Ck - Ak) * t
ht = 2 * s_ + (Ck - 2 * s_) * t
Hk = l_ * y + ht * (Ak + (l_ - Ak) * tau)
d2 = sp.diff(1 / Hk, m1, 2)
core = -(sp.Rational(1, 2) * d2 + u / 4 * sp.diff(d2, u))
core = core.subs(m1, 1)
_np = {k: sp.lambdify((t, y, x, s_, u), v, "numpy", cse=True)
       for k, v in {"Z": core, "Zy": sp.diff(core, y), "Zyy": sp.diff(core, y, 2)}.items()}
_mpk = {k: sp.lambdify((t, y, x, s_, u), v, "mpmath", cse=True)
        for k, v in {"Z": core, "Zy": sp.diff(core, y), "Zyy": sp.diff(core, y, 2)}.items()}

def kernel_np(which, yv, xv, sv, NT=48):
    """t-integral of the kernel integrand by composite Gauss-Legendre with geometric
    breaks at the scale y + 2s, where the integrand varies fastest."""
    q = np.sqrt(1 - sv * sv)
    xt, wt = npleg.leggauss(NT)
    d = yv + 2 * sv
    br = [0.0] + [d * 4.0**k for k in range(0, 80) if d * 4.0**k < 0.5] + [0.5, 1.0]
    out = 0.0
    for a_, b_ in zip(br[:-1], br[1:]):
        tt = 0.5 * (b_ - a_) * (xt + 1) + a_
        out = out + np.sum(0.5 * (b_ - a_) * wt * _np[which](tt, yv, xv, sv, 1j * q))
    return out

def kernel_mp(which, yv, xv, sv):
    sv = mp.mpf(sv); q = mp.sqrt(1 - sv * sv)
    f = lambda tt: _mpk[which](tt, mp.mpf(yv), mp.mpf(xv), sv, 1j * q)
    d = mp.mpf(yv) + 2 * sv
    pts = [mp.mpf(0)]; p = min(d, mp.mpf(1) / 4)
    while p < mp.mpf(1) / 2:
        pts.append(p); p *= 4
    return mp.quad(f, pts + [mp.mpf(1) / 2, mp.mpf(1)])

# ------------------------------------------- horizon value of the hair, closed form
uu, ss, xx = sp.symbols("u s x")
mm = sp.Symbol("m1")
arg = sp.log(((mm + ss)**2 - uu**2) / (2 * ss * (mm + ss + uu * xx))) / (mm**2 - ss**2 - uu**2 - 2 * ss * uu * xx)
dd = sp.diff(arg, mm, 2)
Zplus_expr = -(sp.Rational(1, 2) * dd + uu / 4 * sp.diff(dd, uu)).subs(mm, 1)
Zplus = sp.lambdify((uu, ss, xx), Zplus_expr, "mpmath", cse=True)

def Z_horizon(q, xv):
    sv = mp.sqrt(1 - mp.mpf(q)**2)
    return Zplus(1j * mp.mpf(q), sv, mp.mpf(xv))

def S_loc(ch, s):
    """Local (non-area) term of the Wald entropy at unit mass."""
    s = mp.mpf(s); q = mp.sqrt(1 - s * s); h = 1 + s
    def g(xv):
        Z = Zplus(1j * q, s, xv); G3 = (h + 1j * q * xv)**-3
        if ch == "GB":
            return mp.re(Z) * mp.re(G3)
        if ch == "CS":
            return mp.im(Z) * mp.im(G3)
        return mp.re(mp.conj(Z) * G3)
    return -2 * mp.pi * h * mp.quad(g, [-1, -mp.mpf(1) / 2, 0, mp.mpf(1) / 2, 1])

# asymptotic charges of the hair, Z -> -d/r + p cos(theta)/r^2
def monopole(s):
    s = mp.mpf(s); return s / (4 * (1 + s))

def dipole(s):
    s = mp.mpf(s); q = mp.sqrt(1 - s * s); return q * (1 + 2 * s + 2 * s * s) / (8 * (1 + s)**2)

# ----------------------------------------------------------------- validations
def validate():
    # horizon closed form against the kernel
    for (qv, xv) in (("0.6", "0.3"), ("0.95", "-0.7")):
        sv = mp.sqrt(1 - mp.mpf(qv)**2)
        a = Z_horizon(qv, xv); b = kernel_mp("Z", 0, xv, sv)
        assert abs(a - b) < mp.mpf("1e-25"), (qv, xv, a, b)
    # double-precision kernel against its high-precision evaluation
    sv = 1e-3; xv = 0.45
    for k in ("Zy", "Zyy"):
        a = kernel_np(k, 0.0, xv, sv); b = complex(kernel_mp(k, 0, xv, sv))
        assert abs(a - b) <= 1e-12 * abs(b), (k, a, b)
    # extremal value of the total energy and the two static values
    assert abs(E_tot(mp.mpf("1e-20")) - E0) < mp.mpf("1e-15")
    qv = mp.mpf("0.01"); sv = mp.sqrt(1 - qv * qv)
    assert abs(E_ch("GB", sv) - (mp.mpf(73) / 3840 - mp.mpf(21) / 2560 * qv**2)) < mp.mpf("1e-7")
    assert abs(E_ch("CS", sv) - mp.mpf(709) / 57344 * qv**2) < mp.mpf("1e-7")
    # asymptotic charges against the kernel at large radius
    sv = mp.sqrt(1 - mp.mpf("0.9")**2); yv = mp.mpf(10)**7; r = yv + 1 + sv
    z0 = kernel_mp("Z", yv, 0, sv); z1 = kernel_mp("Z", yv, mp.mpf(1) / 2, sv)
    assert abs(mp.re(z0) * r + monopole(sv)) < mp.mpf("1e-7")
    assert abs(2 * mp.im(z1) * r * r - dipole(sv)) < mp.mpf("1e-7")
    # energy of the GB sector as the overlap of the hair with its source at q = 0
    Zs = lambda r: -1 / (8 * r) - 1 / (8 * r**2) - 1 / (6 * r**3)
    ov = -2 * mp.quad(lambda r: Zs(r) * 3 / r**4, [2, 4, mp.inf])
    assert abs(ov - mp.mpf(73) / 3840) < mp.mpf("1e-20")
    print("validations passed")

# ------------------------------------------------------------------ null trace
def U0(xv): return (xv**6 + 3*xv**4 + 15*xv**2 - 3) / (8 * (1 + xv**2)**3)
def V0(xv): return -0.75*xv*np.arctan(xv) - (3*xv**8 + 4*xv**6 + 16*xv**4 + 36*xv**2 - 3) / (4*(1 + xv**2)**4)
def W0(xv): return -1.5 * (1 - xv**2)**3 / (1 + xv**2)**4
def dU0(xv): return 6 * xv * (1 - xv**2) / (1 + xv**2)**4
X_STAR = 0.438341506096152211

def horizon_trace(sv, xv):
    """delta^2 times the principal null Ricci contraction on the horizon, delta = 2s."""
    q = np.sqrt(1 - sv * sv); h = 1 + sv
    Zy = kernel_np("Zy", 0.0, xv, sv); Zyy = kernel_np("Zyy", 0.0, xv, sv)
    S = 2 * abs(Zy)**2 - 2 * ((h - 1j * q * xv)**(-3) * Zyy).real
    return 4 * sv * sv * S

# ---------------------------------------------------------------------- style
# Colors follow the entity in every figure: blue for the dilaton (GB) sector,
# orange for the axion (CS) sector, ink for their sum.  The categorical set
# (blue, orange, aqua) passes color-vision-deficiency and contrast checks.
INK = "#222222"; BLUE = "#1b64be"; ORANGE = "#c0571d"; AQUA = "#00a888"; VIOLET = "#6a4ce2"
GREY = "#7f8c8d"
COL = {"GB": BLUE, "CS": ORANGE, "tot": INK}
LST = {"GB": "--", "CS": "-.", "tot": "-"}
LAB = {"GB": "GB (dilaton)", "CS": "CS (axion)", "tot": "Sum"}
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#0e3d7e", "#2370cd", "#84b9f3", "#efefef", "#f0a3a3", "#dc3c3d", "#8f1d1e"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "lines.linewidth": 1.6, "axes.grid": True,
    "grid.color": "#dde2e5", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans",
})
FIGSIZE = (3.35, 2.6)
FIGSIZE_TOP = (3.35, 2.85)          # panels with a spin scale on the upper axis
FIGSIZE_MAP = (3.35, 2.6)

def save(fig, name):
    fig.tight_layout(pad=0.35)
    fig.savefig(f"{OUT}/{name}", format="pdf")
    plt.close(fig)
    print("wrote", name)

def spin_axis(ax, smin):
    """Upper axis that labels values of s by the distance to the Kerr bound, 1 - q."""
    ks = [k for k in (1, 3, 5, 7, 9) if np.sqrt(2 * 10.0**-k - 10.0**(-2 * k)) > smin]
    top = ax.secondary_xaxis("top")
    top.set_xticks([np.sqrt(2 * 10.0**-k - 10.0**(-2 * k)) for k in ks])
    top.set_xticklabels([r"$10^{-%d}$" % k for k in ks])
    top.minorticks_off()
    top.set_xlabel(r"$1-q$", labelpad=3)
    top.tick_params(length=3, width=0.6)
    top.spines["top"].set_linewidth(0.7)

S_LABEL = r"$s=\sqrt{1-q^2}$"

# ------------------------------------------------------------------- figures
def hair_grid(qv, rmax=8.7, nr=96, nth=37):
    """First-order hair Z on a polar grid that covers the meridional plane."""
    sv = float(np.sqrt(1 - qv * qv)); h = 1 + sv
    yy = (rmax - h) * np.linspace(0, 1, nr)**2
    th = np.linspace(0, np.pi / 2, nth)
    Zq = np.array([[kernel_np("Z", yv, np.cos(tv), sv) for tv in th] for yv in yy])
    # reflection through the equator conjugates Z, and Z is axisymmetric
    Zh = np.concatenate([Zq, np.conj(Zq[:, -2::-1])], axis=1)       # 0 <= theta <= pi
    thh = np.concatenate([th, np.pi - th[-2::-1]])
    Z = np.concatenate([Zh, Zh[:, -2::-1]], axis=1)                 # 0 <= theta <= 2 pi
    th2 = np.concatenate([thh, 2 * np.pi - thh[-2::-1]])
    return h + yy, th2, Z, sv

def fig_hair_maps(qv=0.9):
    rr, th, Z, sv = hair_grid(qv)
    h = 1 + sv
    R, TH = np.meshgrid(rr, th, indexing="ij")
    X = R * np.sin(TH); Y = R * np.cos(TH)
    for part, name, lab in ((Z.real, "hair_map_dilaton.pdf", r"dilaton cloud, $Z_R$"),
                            (Z.imag, "hair_map_axion.pdf", r"axion cloud, $Z_I$")):
        vmax = float(np.max(np.abs(part)))
        fig = plt.figure(figsize=FIGSIZE_MAP)
        wax = 0.61; hax = wax * FIGSIZE_MAP[0] / FIGSIZE_MAP[1]
        ax = fig.add_axes([0.135, 0.165, wax, hax])
        cax = fig.add_axes([0.135 + wax + 0.025, 0.165, 0.035, hax])
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
        levels = np.linspace(-vmax, vmax, 25)
        cf = ax.contourf(X, Y, part, levels=levels, cmap=DIVERGING, norm=norm)
        cf.set_edgecolor("face")
        ax.contour(X, Y, part, levels=[0.0], colors=[GREY], linewidths=0.7)
        tt = np.linspace(0, 2 * np.pi, 400)
        ax.fill(h * np.sin(tt), h * np.cos(tt), color=INK, zorder=5)
        rerg = 1 + np.sqrt(1 - qv * qv * np.cos(tt)**2)
        ax.plot(rerg * np.sin(tt), rerg * np.cos(tt), color=INK, lw=0.8, ls=(0, (4, 3)), zorder=6)
        ax.set_aspect("equal"); ax.set_xlim(-6, 6); ax.set_ylim(-6, 6)
        ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_yticks([-6, -3, 0, 3, 6])
        ax.grid(False)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(True)
        ax.set_xlabel(r"$r\,\sin\theta$"); ax.set_ylabel(r"$r\,\cos\theta$", labelpad=1)
        cb = fig.colorbar(cf, cax=cax, ticks=np.round(np.linspace(-vmax, vmax, 5), 2))
        cb.set_label(lab); cb.outline.set_linewidth(0.5); cb.ax.tick_params(length=2, width=0.5)
        fig.savefig(f"{OUT}/{name}", format="pdf")
        plt.close(fig)
        print("wrote", name)

def fig_horizon_scalars():
    xs = np.linspace(-1, 1, 161)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    styles = (("0.5", ":"), ("0.9", "--"), ("0.99", "-"))
    for qv, ls in styles:
        vals = [Z_horizon(qv, xv) for xv in xs]
        ax.plot(xs, [float(mp.re(v)) for v in vals], color=BLUE, ls=ls)
        ax.plot(xs, [float(mp.im(v)) for v in vals], color=ORANGE, ls=ls)
    ax.set_xlabel(r"$x=\cos\theta$")
    ax.set_ylabel(r"clouds on the horizon, $Z_+$")
    ax.set_xlim(-1, 1); ax.set_ylim(-0.33, 0.25)
    handles = [Line2D([], [], color=BLUE, lw=1.6, label=r"dilaton, $Z_R$"),
               Line2D([], [], color=ORANGE, lw=1.6, label=r"axion, $Z_I$")]
    handles += [Line2D([], [], color=INK, lw=1.3, ls=ls, label=f"$q={qv}$") for qv, ls in styles]
    ax.legend(handles=handles, loc="lower center", ncol=3, handlelength=1.9, columnspacing=1.0,
              fontsize=7, borderaxespad=0.2)
    save(fig, "horizon_scalars.pdf")

def fig_energies():
    qs = np.concatenate([np.linspace(0.0, 0.9, 91), 1 - np.logspace(-1, -6, 100)[1:]])
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for ch in ("tot", "GB", "CS"):
        ax.plot(qs, [float(energy_q(ch, qv)) for qv in qs], color=COL[ch], ls=LST[ch], label=LAB[ch])
        ax.plot([1.0], [float(EBAR[ch])], marker="o", ms=4.5, color=COL[ch], mec="white", mew=0.8,
                clip_on=False, zorder=6)
    ax.set_xlabel(r"spin $q=J/M^2$"); ax.set_ylabel(r"cloud energy, $E_i=4m^3\mathcal{E}_i/\lambda^2$")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.16)
    ax.legend(loc="upper left")
    save(fig, "scalar_energies.pdf")

def fig_charges_fixed_potentials():
    ss_ = np.logspace(np.log10(0.999), -4, 120)
    fig, ax = plt.subplots(figsize=FIGSIZE_TOP)
    for ch in ("GB", "CS"):
        M, J = [], []
        for sv in ss_:
            sv = mp.mpf(sv); qv = mp.sqrt(1 - sv**2); E = E_ch(ch, sv); Ep = dE_ch(ch, sv)
            M.append(float(32 * E)); J.append(float(32 * qv * (3 * E - sv * (1 + sv) * Ep)))
        ax.plot(ss_, M, color=COL[ch], ls="-")
        ax.plot(ss_, J, color=COL[ch], ls="--")
    # extremal values reported by Lam, Horowitz and Yunes, drawn at the right edge
    xe = 6.2e-5
    ax.plot([xe, xe], [1.77, 5.30], ls="none", marker="o", ms=5.5, mfc="white", mec=ORANGE, mew=1.2, clip_on=False, zorder=6)
    ax.plot([xe, xe], [3.0, 8.9], ls="none", marker="s", ms=5.5, mfc="white", mec=BLUE, mew=1.2, clip_on=False, zorder=6)
    ax.set_xscale("log"); ax.set_xlim(1.0, 1e-4)
    ax.set_xlabel(S_LABEL); ax.set_ylabel(r"shifts at fixed $T$ and $\Omega$")
    ax.set_ylim(0, 10)
    handles = [Line2D([], [], color=BLUE, lw=1.6, label="GB (dilaton)"),
               Line2D([], [], color=ORANGE, lw=1.6, label="CS (axion)"),
               Line2D([], [], color=INK, lw=1.3, ls="-", label=r"$64\,m^3M_{2,i}^{T,\Omega}$"),
               Line2D([], [], color=INK, lw=1.3, ls="--", label=r"$64\,m^2J_{2,i}^{T,\Omega}$")]
    ax.legend(handles=handles, loc="upper left", fontsize=7, handlelength=2.0)
    spin_axis(ax, 1e-4)
    save(fig, "charges_fixed_potentials.pdf")

def fig_entropy_fixed_charges():
    ss_ = np.logspace(np.log10(0.999), -4, 120)
    fig, ax = plt.subplots(figsize=FIGSIZE_TOP)
    for ch in ("tot", "GB", "CS"):
        ax.plot(ss_, [float(S2_MJ(ch, sv) / mp.pi) for sv in ss_], color=COL[ch], ls=LST[ch], label=LAB[ch],
                zorder=3 if ch == "tot" else 2)
    ser = [float(S2_series(mp.sqrt(1 - mp.mpf(sv)**2)) / 64) for sv in ss_]
    ax.plot(ss_, ser, color=GREY, lw=1.2, ls=(0, (1, 1.5)), label=r"slow rotation, $O(q^6)$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1.0, 1e-4); ax.set_ylim(3e-4, 4e3)
    ax.set_xlabel(S_LABEL); ax.set_ylabel(r"entropy shift, $M^2 S^{M,J}_{2,i}/\pi$")
    ax.legend(loc="upper left", fontsize=7)
    spin_axis(ax, 1e-4)
    save(fig, "entropy_fixed_charges.pdf")

def fig_shifts_fixed_charges():
    qs = np.linspace(0.02, 0.95, 94)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for ch in ("GB", "CS"):
        sv = [mp.sqrt(1 - mp.mpf(qv)**2) for qv in qs]
        ax.plot(qs, [float(T2_MJ(ch, z) / T0(z)) for z in sv], color=COL[ch], ls="-")
        ax.plot(qs, [float(O2_MJ(ch, z) / O0(z)) for z in sv], color=COL[ch], ls="--")
    ax.axhline(0, color=GREY, lw=0.7)
    qz = brentq(lambda qv: float(O2_MJ("GB", mp.sqrt(1 - mp.mpf(qv)**2))), 0.5, 0.9, xtol=1e-12)
    ax.plot([qz], [0.0], marker="o", ms=4.5, color=BLUE, mec="white", mew=0.8, zorder=6)
    ax.set_xlim(0, 0.95); ax.set_ylim(-0.07, 0.18)
    ax.set_xlabel(r"spin $q=J/M^2$"); ax.set_ylabel(r"relative shift, units of $\lambda^2/M^4$")
    handles = [Line2D([], [], color=BLUE, lw=1.6, label="GB (dilaton)"),
               Line2D([], [], color=ORANGE, lw=1.6, label="CS (axion)"),
               Line2D([], [], color=INK, lw=1.3, ls="-", label=r"$T^{M,J}_{2,i}/T_0$"),
               Line2D([], [], color=INK, lw=1.3, ls="--", label=r"$\Omega^{M,J}_{2,i}/\Omega_0$")]
    ax.legend(handles=handles, loc="upper left", fontsize=7, handlelength=2.0)
    save(fig, "shifts_fixed_charges.pdf")
    print("zero of the GB angular-velocity shift at q =", qz)

def fig_area_entropy():
    old = mp.mp.dps; mp.mp.dps = 25
    qs = np.concatenate([np.linspace(0.02, 0.9, 45), np.linspace(0.905, 0.99, 35)])
    S, L = [], []
    for qv in qs:
        sv = mp.sqrt(1 - mp.mpf(qv)**2)
        S.append(float(S2_MJ("tot", sv) / mp.pi)); L.append(float(S_loc("tot", sv) / mp.pi))
    A = np.subtract(S, L)
    qz = brentq(lambda qv: float((S2_MJ("tot", mp.sqrt(1 - mp.mpf(qv)**2))
                                  - S_loc("tot", mp.sqrt(1 - mp.mpf(qv)**2))) / mp.pi), 0.9, 0.99, xtol=1e-10)
    mp.mp.dps = old
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(qs, S, color=INK, ls="-", label=r"entropy, $S_2^{M,J}$")
    ax.plot(qs, A, color=AQUA, ls="--", label=r"area term, $A_2^{M,J}/4$")
    ax.plot(qs, L, color=VIOLET, ls="-.", label=r"local term, $S_{\rm loc}$")
    ax.axhline(0, color=GREY, lw=0.7)
    ax.plot([qz], [0.0], marker="o", ms=4.5, color=AQUA, mec="white", mew=0.8, zorder=6)
    ax.set_xlim(0, 0.99); ax.set_ylim(-0.12, 0.6)
    ax.set_xlabel(r"spin $q=J/M^2$"); ax.set_ylabel(r"shift, units of $\pi\lambda^2/M^2$")
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "area_entropy_fixed_charges.pdf")
    print("zero of the area shift at q =", qz)

def fig_temperature_fixed_charges():
    ss_ = np.logspace(np.log10(0.999), -4, 120)
    fig, ax = plt.subplots(figsize=FIGSIZE_TOP)
    for ch in ("GB", "CS"):
        ax.plot(ss_, [float(T2_MJ(ch, sv) / T0(sv)) for sv in ss_], color=COL[ch], ls=LST[ch], label=LAB[ch])
    for ch in ("GB", "CS"):
        a = float(EBAR[ch]); sel = ss_ < 0.05
        ax.plot(ss_[sel], a / (2 * ss_[sel]**2), color=GREY, lw=1.0, ls=(0, (1, 1.5)),
                label=r"$\bar E_i/(2s^2)$" if ch == "GB" else None)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1.0, 1e-4)
    ax.set_xlabel(S_LABEL); ax.set_ylabel(r"temperature shift, $M^4\,T^{M,J}_{2,i}/T_0$")
    ax.legend(loc="upper left", fontsize=7)
    spin_axis(ax, 1e-4)
    save(fig, "temperature_fixed_charges.pdf")

def fig_entropy_fixed_TJ():
    ss_ = np.logspace(-5, np.log10(0.6), 120)
    fig, ax = plt.subplots(figsize=FIGSIZE_TOP)
    for ch in ("GB", "CS"):
        v = []
        for sv in ss_:
            sv = mp.mpf(sv); c = mp.sqrt(1 - sv**2); E = E_ch(ch, sv); Ep = dE_ch(ch, sv)
            v.append(float(c * (1 + sv) * (2 * c**2 * Ep - 3 * sv * E) / (2 - 2 * sv - sv**2)))
        ax.plot(ss_, v, color=COL[ch], ls=LST[ch], label=LAB[ch])
    cgb = float(mp.mpf(509) / 1680 + mp.log(2) / 8 - 3 * mp.pi / 128)
    sel = ss_ < 1e-2
    ax.plot(ss_[sel], 0.25 * np.log(ss_[sel]) + cgb, color=GREY, lw=1.0, ls=(0, (1, 1.5)), label="extremal behavior")
    ccs = -float(mp.mpf(493) / 3360 + 3 * mp.pi / 128)
    ax.axhline(ccs, color=GREY, lw=1.0, ls=(0, (1, 1.5)))
    ax.set_xscale("log"); ax.set_xlim(0.6, 1e-5)
    ax.set_xlabel(S_LABEL); ax.set_ylabel(r"entropy shift, $J\,S^{T,J}_{2,i}/\pi$")
    ax.legend(loc="lower left", fontsize=7)
    spin_axis(ax, 1e-5)
    save(fig, "entropy_fixed_TJ.pdf")

def fig_null_trace():
    xs = np.linspace(0, 1, 121)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(xs, U0(xs), color=INK, label=r"limit $U(x)$")
    for sv, col, ls in ((0.02, AQUA, "--"), (0.005, "#00604f", "-.")):
        ax.plot(xs, [horizon_trace(sv, xv) for xv in xs], color=col, ls=ls, label=f"$s={sv}$")
    ax.axvline(X_STAR, color=GREY, lw=0.9, ls=(0, (1, 1.5)))
    ax.axhline(0, color=GREY, lw=0.7)
    ax.set_xlabel(r"$x=\cos\theta$"); ax.set_ylabel(r"horizon focusing term, $4s^2\,\mathcal{S}$")
    ax.set_xlim(0, 1)
    ax.legend(loc="lower right")
    save(fig, "null_trace.pdf")

def fig_null_root_drift():
    svals = np.logspace(-2.125, -7, 40)
    drift = []
    for sv in svals:
        g = lambda xv: horizon_trace(sv, xv)
        lo, hi = X_STAR, X_STAR + 2.5 * sv
        xz = brentq(g, lo, hi, xtol=1e-17, rtol=1e-15, maxiter=200)
        drift.append((xz - X_STAR) / (2 * sv))
    lead = -(V0(X_STAR) + W0(X_STAR) / 2) / dU0(X_STAR)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.axhline(lead, color=GREY, ls=(0, (4, 3)), lw=1.1, label="analytic limit")
    ax.plot(svals, drift, color="#00604f", marker="o", ms=3.6, mec="white", mew=0.5, lw=1.0, label="zero of the focusing term")
    ax.set_xscale("log"); ax.set_xlim(svals[0] * 1.3, svals[-1] / 1.3)
    ax.set_xlabel(r"$s$"); ax.set_ylabel(r"displacement, $(x_{\rm zero}-x_*)/(2s)$")
    ax.legend(loc="upper right")
    save(fig, "null_root_drift.pdf")
    print("analytic limit", lead, " value at the smallest s", drift[-1])

def report_numbers():
    """Table I and the numbers quoted in the text, from the closed forms."""
    S = lambda qv: mp.sqrt(1 - mp.mpf(qv)**2)
    print("extremal energies: E0 = %.10f, D0 = %.10f, GB %.7f, CS %.7f" % (E0, D0, EBAR["GB"], EBAR["CS"]))
    print("E0/E(1) = %.3f;  32*EBAR = %.5f (GB), %.5f (CS);  96*EBAR = %.5f, %.5f"
          % (E0 / (mp.mpf(73) / 3840), 32 * EBAR["GB"], 32 * EBAR["CS"], 96 * EBAR["GB"], 96 * EBAR["CS"]))
    qmin = brentq(lambda qv: float(dE_ch("GB", S(qv))), 0.6, 0.95, xtol=1e-12)
    print("minimum of E_GB at q = %.4f, ratio to the static value %.4f" % (qmin, E_ch("GB", S(qmin)) / (mp.mpf(73) / 3840)))
    print("E_GB = E_CS at q =", ["%.7f" % brentq(lambda qv: float(D_dif(S(qv))), a, b, xtol=1e-13) for a, b in ((0.7, 0.9), (0.95, 0.999))])
    print("zero of the GB angular-velocity shift at q = %.7f" % brentq(lambda qv: float(O2_MJ("GB", S(qv))), 0.5, 0.9, xtol=1e-13))
    for ch in ("GB", "CS", "tot"):
        print("zero of the area shift (%s) at q = %.7f" % (ch, brentq(lambda qv: float(S2_MJ(ch, S(qv)) - S_loc(ch, S(qv))), 0.9, 0.99, xtol=1e-10)))
    def S2_TO(ch, s):
        s = mp.mpf(s); return mp.pi * (1 + s) * (3 * E_ch(ch, s) + (1 - s * s) * dE_ch(ch, s))
    for ch in ("GB", "CS"):
        sz = brentq(lambda z: float(S2_TO(ch, z)), 0.02, 0.6, xtol=1e-13)
        print("zero of the entropy shift at fixed T, Omega (%s) at q = %.4f" % (ch, mp.sqrt(1 - mp.mpf(sz)**2)))
    print("extremal limit of m^2 S2 (CS) at fixed T, Omega: %.4f" % (mp.pi * (3 * EBAR["CS"] - mp.mpf(493) / 3360 - 3 * mp.pi / 128)))
    for qv in ("0.7", "0.998"):
        print("q = %s: T2/T0 = %.4f, Omega2/Omega0 = %.4f, S2/S0 = %.4f (sum of the sectors, units of lambda^2/M^4)"
              % (qv, T2_MJ("tot", S(qv)) / T0(S(qv)), O2_MJ("tot", S(qv)) / O0(S(qv)), S2_MJ("tot", S(qv)) / (2 * mp.pi * (1 + S(qv)))))
    print("ratio of T2/T0 at q = 0.998 to its static value: %.0f" % (T2_MJ("tot", S("0.998")) / T0(S("0.998")) / (mp.mpf(73) / 7680)))
    for qv in ("0.5", "0.7", "0.8", "0.9"):
        print("slow-rotation series through q^6 at q = %s: relative error %.4f" % (qv, S2_series(mp.mpf(qv)) / (64 * S2_MJ("tot", S(qv)) / mp.pi) - 1))
    sD = mp.sqrt(3) - 1; qD = mp.sqrt(1 - sD**2)
    print("Davies point: q_D = %.6f, maximum Kerr temperature times sqrt(J) = %.6f" % (qD, sD * mp.sqrt(qD) / (4 * mp.pi * (1 + sD))))
    for ch in ("GB", "CS", "tot"):
        print("  coefficient of lambda^2/J^2 in the maximum temperature (%s): %.5f" % (ch, T2_MJ(ch, sD) / T0(sD) * qD**2))
    def T_at(Mv, eps):                      # temperature at J = 1 through second order
        q = 1 / mp.mpf(Mv)**2; s = mp.sqrt(1 - q * q)
        return T0(s) / Mv + eps * T2_MJ("tot", s) / mp.mpf(Mv)**5
    eps = mp.mpf("1e-6"); M0 = 1 / mp.sqrt(qD)
    M1 = mp.findroot(lambda Mv: mp.diff(lambda z: T_at(z, eps), Mv), M0)
    print("  displacement of the Davies spin: %.4f lambda^2/M^4" % ((1 / M1**2 - qD) / eps * M0**4))
    print("extremality bound: E0/2 = %.5f; 32*EBAR = %.3f (GB), %.3f (CS) in units of alpha^2/M^4" % (E0 / 2, 32 * EBAR["GB"], 32 * EBAR["CS"]))
    print("Table I (q, sector, E_i, T2, Omega2, S2, S_loc, A2/4)")
    for qv in ("0.5", "0.7", "0.9", "0.99"):
        for ch in ("GB", "CS"):
            s = S(qv); v = [E_ch(ch, s), T2_MJ(ch, s), O2_MJ(ch, s), S2_MJ(ch, s), S_loc(ch, s), S2_MJ(ch, s) - S_loc(ch, s)]
            print("  %-5s %s  " % (qv, ch) + "  ".join("%11.8f" % float(x) for x in v))

FIGURES = (fig_hair_maps, fig_horizon_scalars, fig_energies, fig_charges_fixed_potentials,
           fig_entropy_fixed_charges, fig_shifts_fixed_charges, fig_area_entropy,
           fig_temperature_fixed_charges, fig_entropy_fixed_TJ, fig_null_trace, fig_null_root_drift)

if __name__ == "__main__":
    validate()
    wanted = sys.argv[2:]                 # optional list of functions to run
    if "report_numbers" in wanted:
        report_numbers()
    for f in FIGURES:
        if not wanted or f.__name__ in wanted:
            f()
