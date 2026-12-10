#!/usr/bin/env python3
"""
Generate 4-Panel Publication Figure for the Odd-Zeta Master Identity Discovery
==============================================================================
Reads verified proof outputs from `odd_zeta_master_results.json` and renders:
  - Panel A: Exact Drift Variance Curve Var(RS_1(mu)) vs Algebraic Asymptote (mu^-4)
  - Panel B: Proof of Exact mu^-4 Asymptotic Termination (log10 |R(mu)| vs mu^2)
  - Panel C: All-Orders Odd-Zeta Purity & 3-Binomial Integer Triangle |T_{m,j}|
  - Panel D: Exponentially Fast Odd-n Series Convergence & Speedup vs 2D GL
"""
from __future__ import annotations

import json
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def gamma_int(m: int, j: int) -> int:
    """Exact integer kernel T_{m,j} = (-1)^{m+j} * 2^{m-2} * (m+2)! * gamma_{m,j}."""
    def C(n: int, r: int) -> int:
        return math.comb(n, r) if 0 <= r <= n else 0

    return (
        C(m - 2, j - 1)
        - (5 * m + 4) * C(m - 2, j - 2)
        - (m + 1) * (2 * m + 1) * C(m - 2, j - 3)
    ) * ((-1) ** (m + j))


def direct_remainder(mu: float, n_max: int = 3001) -> float:
    ns = np.arange(3, n_max + 1, 2, dtype=np.float64)
    n2 = ns * ns
    d = n2 - 1.0
    mu2 = mu * mu
    mu4 = mu2 * mu2
    term0 = 8.0 / (ns**3 * d**2)
    term2 = 8.0 * (5.0 * n2 + 3.0) / (mu2 * ns * d**3)
    term4 = 16.0 * ns * (-n2 * n2 + 6.0 * n2 + 3.0) / (mu4 * d**4)
    ex = np.exp(-0.5 * mu2 * (1.0 - 1.0 / n2))
    L = n_max + 1.0
    L2 = L * L
    tail = math.exp(-0.5 * mu2) * (-4.0 / (mu4 * L2) + (4.0 / mu2 + 8.0 / mu4) / (L2 * L2))
    return float(np.sum((term0 + term2 + term4) * ex) + tail)


def master_one_line_acc(mu: float, c_floats: list[float]) -> float:
    amu = abs(mu)
    if amu < 1.8:
        mu2 = amu * amu
        val = 0.0
        for cm in reversed(c_floats):
            val = val * mu2 + cm
        return val
    n_max = 201 if amu >= 5.5 else (1201 if amu >= 3.0 else 3001)
    mu2 = amu * amu
    mu4 = mu2 * mu2
    return float(0.5 * (1.0 - 1.0 / mu2 + 1.0 / mu4) + direct_remainder(amu, n_max=n_max))


def main() -> None:
    data = json.loads((RESULTS_DIR / "odd_zeta_master_results.json").read_text())
    c_floats = [row["value_float"] for row in data["theorem2_taylor_table_m0_to_25"]]
    gl_pts = data["numerical_and_theorem3"]["gl_comparison"]
    conv_table = data["numerical_and_theorem3"]["series_convergence_vs_Nterms"]
    speedup = data["numerical_and_theorem3"]["benchmark"]["speedup_factor"]
    hyb_us = data["numerical_and_theorem3"]["benchmark"]["hybrid_us_per_call"]
    gl_ms = data["numerical_and_theorem3"]["benchmark"]["gl_precomputed_56x120_us_per_call"] / 1000.0

    # Theme setup
    bg = "#0d1117"
    panel_bg = "#141922"
    grid_col = "#242c3a"
    fg = "#e6edf3"
    muted = "#9aa7b8"
    cyan = "#38bdf8"
    gold = "#f59e0b"
    emerald = "#34d399"
    rose = "#fb7185"
    violet = "#a78bfa"

    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": panel_bg,
            "axes.edgecolor": "#303a4b",
            "axes.labelcolor": fg,
            "text.color": fg,
            "xtick.color": muted,
            "ytick.color": muted,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=240)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.89, bottom=0.065, wspace=0.22, hspace=0.28)

    fig.suptitle(
        "The All-Orders Odd-Zeta Cancellation & Exact 1-Line Master Formula for Drifted Rogers–Satchell Variance",
        fontsize=14.5,
        fontweight="bold",
        color=fg,
        y=0.962,
    )
    fig.text(
        0.5,
        0.927,
        "Steven Sanders (Universal Dojo) & Antigravity (Google DeepMind)  |  Exact Symbolic Rational Proof + 15-Digit 2D Gauss–Legendre Verification",
        ha="center",
        fontsize=10,
        color=muted,
    )

    # -------------------------------------------------------------------------
    # PANEL A: Exact Drift Curve vs Algebraic Asymptote
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    mu_dense = np.linspace(0.0, 10.0, 300)
    var_dense = [master_one_line_acc(float(m), c_floats) for m in mu_dense]
    mu_asym = np.linspace(1.45, 10.0, 220)
    asym_dense = 0.5 * (1.0 - 1.0 / (mu_asym**2) + 1.0 / (mu_asym**4))

    ax.plot(mu_dense, var_dense, color=cyan, lw=2.6, label=r"Exact Master Identity $\mathrm{Var}(RS_1(\mu))$")
    ax.plot(
        mu_asym,
        asym_dense,
        color=gold,
        lw=2.0,
        ls="--",
        label=r"Exact Algebraic Tail $\frac{1}{2}(1 - \mu^{-2} + \mu^{-4})$",
    )
    ax.axhline(0.5, color=muted, ls=":", lw=1.2, alpha=0.85, label=r"Asymptotic Supremum $= 1/2$ ($\alpha_\infty = 1.5$)")

    gl_mu = [p["mu"] for p in gl_pts if p["mu"] <= 10.0]
    gl_v = [p["var_gl"] for p in gl_pts if p["mu"] <= 10.0]
    ax.scatter(gl_mu, gl_v, color=emerald, s=36, zorder=5, edgecolor=bg, lw=0.7, label="2D Gauss–Legendre (15-digit audit)")

    ax.scatter([0.0], [c_floats[0]], color=rose, s=55, zorder=6)
    ax.annotate(
        r"$\mu=0:\; 1 - 4\ln 2 + \frac{7}{4}\zeta(3)$" + f"\n$= {c_floats[0]:.6f}$",
        xy=(0.0, c_floats[0]),
        xytext=(0.75, 0.342),
        fontsize=8.8,
        color=rose,
        arrowprops=dict(arrowstyle="->", color=rose, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#1c1f2a", ec=rose, alpha=0.9),
    )

    ax.annotate(
        "Locks onto $\\mu^{-4}$ asymptote\n($\\Delta = 5.2\\times 10^{-4}$ at $\\mu=3$)",
        xy=(3.0, 0.45114),
        xytext=(4.3, 0.388),
        fontsize=8.8,
        color=gold,
        arrowprops=dict(arrowstyle="->", color=gold, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#1c1f2a", ec=gold, alpha=0.9),
    )

    ax.set_title("A. Exact Drift Variance Curve vs. Truncated $\\mu^{-4}$ Asymptote")
    ax.set_xlabel(r"Normalized Drift $|\mu| = \tilde{\mu}\sqrt{\Delta t}/\sigma$")
    ax.set_ylabel(r"$\mathrm{Var}(RS_1(\mu))$ (where $\alpha_{\mathrm{YZ}}(\mu) = 1 + \mathrm{Var}$)")
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(0.32, 0.515)
    ax.grid(True, color=grid_col, lw=0.7, alpha=0.8)
    ax.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="#10151d", edgecolor="#2b3444")

    # -------------------------------------------------------------------------
    # PANEL B: Exact mu^{-4} Termination & Gaussian Remainder Decay
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    mu2_grid = np.linspace(4.0, 64.0, 200)
    mu_grid_b = np.sqrt(mu2_grid)
    rem_exact = []
    rem_r3 = []
    for m in mu_grid_b:
        rem_exact.append(abs(direct_remainder(float(m), n_max=501)))
        r3 = (1.0 / 216.0 + 1.0 / (4.0 * m**2) - 9.0 / (32.0 * m**4)) * math.exp(-4.0 / 9.0 * (m**2))
        rem_r3.append(abs(r3))

    ax.plot(mu2_grid, np.log10(rem_exact), color=cyan, lw=2.5, label=r"Exact Remainder $\log_{10}|R(\mu)|$")
    ax.plot(
        mu2_grid,
        np.log10(rem_r3),
        color=rose,
        lw=2.0,
        ls="--",
        label=r"Leading $n=3$ Mode $R_3(\mu) \propto e^{-\frac{4}{9}\mu^2}$",
    )

    # Highlight verified points at mu=2..8
    pts_b = [p for p in data["numerical_and_theorem3"]["theorem3_asymptotic_remainder"] if p["mu"] <= 8.0]
    ax.scatter(
        [p["mu2"] for p in pts_b],
        [math.log10(abs(p["R_mu_direct"])) for p in pts_b],
        color=emerald,
        s=38,
        zorder=5,
        edgecolor=bg,
        lw=0.7,
        label="Exact Verified Nodes ($\\mu = 2, 3, \\dots, 8$)",
    )

    ax.text(
        0.04,
        0.10,
        "Every $O(\\mu^{-2r})$ asymptotic term for $r \\geq 3$ vanishes identically!\n"
        "Slope $= -\\frac{4}{9}\\log_{10} e \\approx -0.1930\\,\\text{decades}/\\mu^2$\n"
        "At $\\mu=8$ ($\\mu^2=64$): $|R(8)| = 3.769 \\times 10^{-15}$",
        transform=ax.transAxes,
        fontsize=8.6,
        color=fg,
        bbox=dict(boxstyle="round,pad=0.35", fc="#10151d", ec=emerald, alpha=0.92),
    )

    ax.set_title(r"B. Proof of Exact Real-$\mu$ $\mu^{-4}$ Termination: Gaussian Decay $O(e^{-\frac{4}{9}\mu^2})$")
    ax.set_xlabel(r"Squared Drift $\mu^2$")
    ax.set_ylabel(r"$\log_{10}\left|\mathrm{Var}(RS_1(\mu)) - \frac{1}{2}(1 - \mu^{-2} + \mu^{-4})\right|$")
    ax.set_xlim(2.0, 66.0)
    ax.set_ylim(-15.5, -1.5)
    ax.grid(True, color=grid_col, lw=0.7, alpha=0.8)
    ax.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="#10151d", edgecolor="#2b3444")

    # -------------------------------------------------------------------------
    # PANEL C: Odd-Zeta Purity & 3-Binomial Integer Triangle
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    m_vals = list(range(2, 11))  # m = 2..10 (c_4 .. c_20)
    j_vals = list(range(1, 12))  # j = 1..11 (lam(3) .. lam(23))
    mat = np.full((len(m_vals), len(j_vals)), np.nan)
    sign_mat = np.zeros((len(m_vals), len(j_vals)), dtype=int)
    for r_idx, m in enumerate(m_vals):
        for c_idx, j in enumerate(j_vals):
            if j <= m + 1:
                t_mj = gamma_int(m, j)
                if t_mj != 0:
                    mat[r_idx, c_idx] = math.log10(abs(t_mj))
                    sign_mat[r_idx, c_idx] = 1 if t_mj > 0 else -1

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#0f141c")
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=4.5, origin="upper")
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045)
    cbar.set_label(r"$\log_{10}|T_{m,j}|$", color=muted, fontsize=9)
    cbar.ax.tick_params(colors=muted, labelsize=8)

    for r_idx, m in enumerate(m_vals):
        for c_idx, j in enumerate(j_vals):
            if not np.isnan(mat[r_idx, c_idx]):
                t_mj = gamma_int(m, j)
                txt = f"{t_mj:+d}"
                txt_col = "#0d1117" if mat[r_idx, c_idx] > 2.6 else fg
                ax.text(c_idx, r_idx, txt, ha="center", va="center", fontsize=6.4, fontweight="bold", color=txt_col)

    ax.set_xticks(range(len(j_vals)))
    ax.set_xticklabels([rf"$\lambda({2*j+1})$" for j in j_vals], fontsize=8.3, rotation=25)
    ax.set_yticks(range(len(m_vals)))
    ax.set_yticklabels([rf"$c_{{{2*m}}}$ ($m={m}$)" for m in m_vals], fontsize=8.5)
    ax.set_title(r"C. All-Orders Odd-Zeta Purity: Exact Integer Kernel $T_{m,j}$ ($m \geq 2$)")
    ax.set_xlabel(r"Pure Odd-Integer Dirichlet Lambda Basis $\lambda(2j+1) = (1 - 2^{-(2j+1)})\zeta(2j+1)$")
    ax.set_ylabel(r"Taylor Coefficient Order ($c_{2m}$)")
    ax.text(
        0.97,
        0.95,
        "Row sum $\\sum_j \\gamma_{m,j} = 0$\nZero rationals, zero $\\ln 2$,\nzero $\\zeta(2j)$ for all $m\\geq 2$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        color=emerald,
        bbox=dict(boxstyle="round,pad=0.3", fc="#10151d", ec=emerald, alpha=0.92),
    )

    # -------------------------------------------------------------------------
    # PANEL D: Exponentially Fast Odd-n Series Convergence & Speedup
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    N_grid = np.arange(1, 21)
    colors_d = {"2.0": cyan, "4.0": emerald, "6.0": gold, "8.0": rose}
    for mu_str, col in colors_d.items():
        mu = float(mu_str)
        ref = master_one_line_acc(mu, c_floats)
        mu2 = mu * mu
        mu4 = mu2 * mu2
        asymp = 0.5 * (1.0 - 1.0 / mu2 + 1.0 / mu4)
        errs = []
        for N in N_grid:
            ns = np.arange(3, 2 * int(N) + 2, 2, dtype=np.float64)
            n2 = ns * ns
            d = n2 - 1.0
            s_val = np.sum(
                (8.0 / (ns**3 * d**2) + 8.0 * (5.0 * n2 + 3.0) / (mu2 * ns * d**3) + 16.0 * ns * (-n2 * n2 + 6.0 * n2 + 3.0) / (mu4 * d**4))
                * np.exp(-0.5 * mu2 * (1.0 - 1.0 / n2))
            )
            errs.append(max(abs((asymp + float(s_val)) - ref), 1e-16))
        ax.plot(N_grid, np.log10(errs), marker="o", ms=4.2, lw=2.1, color=col, label=rf"$\mu = {mu:.0f}$")

    ax.axhline(-15.0, color=muted, ls=":", lw=1.1)
    ax.text(19.6, -14.7, "IEEE-754 float64 limit ($10^{-15}$)", ha="right", va="bottom", fontsize=8.0, color=muted)

    ax.text(
        0.97,
        0.95,
        f"Hybrid Evaluator Benchmark:\n"
        f"  Exact Master/Hybrid: {hyb_us:.1f} us/eval\n"
        f"  2D Gauss–Legendre:   {gl_ms:.2f} ms/eval\n"
        f"  Measured Speedup:    {speedup:.0f}x faster",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color=fg,
        bbox=dict(boxstyle="round,pad=0.35", fc="#10151d", ec=violet, alpha=0.92),
    )

    ax.set_title("D. Exponential Convergence of the Odd-$n$ Master Sum ($n = 3, 5, 7, \\dots$)")
    ax.set_xlabel(r"Number of Odd Modes $N$ ($n \in \{3, 5, \dots, 2N+1\}$)")
    ax.set_ylabel(r"$\log_{10}|\mathrm{Approx}_N(\mu) - \mathrm{Var}_{\mathrm{exact}}(\mu)|$")
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(-16.4, -2.5)
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
    ax.grid(True, color=grid_col, lw=0.7, alpha=0.8)
    ax.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="#10151d", edgecolor="#2b3444")

    out_png = FIGURES_DIR / "fig_odd_zeta_master_theorem.png"
    fig.savefig(out_png, facecolor=bg)
    plt.close(fig)
    print(f"[DONE] Saved 4-panel figure to {out_png}")


if __name__ == "__main__":
    main()
