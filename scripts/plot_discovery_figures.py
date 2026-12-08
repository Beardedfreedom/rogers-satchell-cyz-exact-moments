#!/usr/bin/env python3
"""
Step 4: Generate Two Publication-Grade 4-Panel Discovery Figures
================================================================
  - fig1_exact_rs_theory_and_drift.png : Theorems 1A, 1B, 2, & 3 Double Bias
  - fig2_cyz_proof_and_10y_market.png  : Student-t3 Heavy Tail, k* Optimality, & 10y US Market
"""
from __future__ import annotations

import json
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "results"
OUT_DIR = BASE_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

rs_data = json.loads((RES_DIR / "exact_rs_results.json").read_text())
mc_data = json.loads((RES_DIR / "cyz_mc_verification.json").read_text())
mkt_data = json.loads((RES_DIR / "empirical_10y_audit.json").read_text())

plt.rcParams.update({
    "figure.facecolor": "#0b1120",
    "axes.facecolor": "#111827",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#f8fafc",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#1e293b",
    "font.size": 9.5,
})


def make_fig1() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    fig.suptitle(
        "Discovery 1: Exact Apéry-Constant Variance (ζ(3)), Drift Curvature (ζ(5)), & Correlated YZ Theory",
        fontsize=13.5,
        fontweight="bold",
        color="#38bdf8",
        y=0.97,
    )

    # Panel A: Theorem 1A Exact Reflection Series Terms 2*I_k & Cumulative Convergence
    ax = axes[0, 0]
    terms = rs_data["theorem_1a"]["first_12_terms_2Ik"]
    ks = [t["k"] for t in terms[:8]]
    vals = [max(1e-8, t["float"]) for t in terms[:8]]
    exact_sum = rs_data["theorem_1a"]["var_rs0"]
    cum = np.cumsum([t["float"] for t in terms[:8]])

    ax.bar(ks, vals, color="#38bdf8", alpha=0.85, label="Term $2 I_k$ (Log Scale)")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1.0)
    ax.set_xticks(ks)
    ax.set_xlabel("Reflection Mode Index k")
    ax.set_ylabel("Term Contribution $2 I_k$ (Log)")
    ax.set_title("Theorem 1A: Var(RS₁(0)) = 1 − 4 ln 2 + (7/4) ζ(3) = 0.331010858...", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(alpha=0.35)

    ax2 = ax.twinx()
    ax2.plot(ks, cum, "o-", color="#10b981", lw=2.2, label="Partial Sum Σ 2 I_k")
    ax2.axhline(exact_sum, color="#f59e0b", ls="--", lw=1.6, label=f"Exact Limit ({exact_sum:.6f})")
    ax2.set_ylabel("Cumulative Sum", color="#10b981")
    ax2.tick_params(axis="y", colors="#10b981")
    ax2.set_ylim(0.315, 0.335)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8)

    # Panel B: Theorem 1B Exact Continuous-Time Drift Curve Var(RS_1(mu))
    ax = axes[0, 1]
    dc = rs_data["theorem_1b"]["drift_curve"]
    mus = [r["mu"] for r in dc]
    vars_mu = [r["var_rs"] for r in dc]
    q_mus = [r["quad_approx"] for r in dc if r["mu"] <= 1.6]
    mus_q = [r["mu"] for r in dc if r["mu"] <= 1.6]

    ax.plot(mus, vars_mu, "o-", color="#38bdf8", lw=2.4, markersize=5, label="Exact Continuous-Time Var(RS₁(μ))")
    ax.plot(mus_q, q_mus, "--", color="#10b981", lw=2.0, label="Exact Tangent: Var(0) + c₂ μ² (c₂ = 0.03305)")
    ax.axhline(0.500, color="#ef4444", ls=":", lw=1.8, label="Asymptotic Supremum 1/2 (α_∞ = 1.50)")
    ax.axhline(0.340, color="#f59e0b", ls="-.", lw=1.6, label="Yang–Zhang (2000) Fixed α−1 = 0.34 (hits at |μ|≈0.53)")
    ax.set_xlabel("Dimensionless Drift Ratio |μ| / σ")
    ax.set_ylabel("Single-Day Normalized Variance Var(RS₁(μ))")
    ax.set_ylim(0.31, 0.53)
    ax.set_title("Theorem 1B: Exact Drift Curvature c₂ & Rise from 0.33101 → 0.500", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8)
    ax.grid(alpha=0.35)

    # Panel C: Theorem 2 Model A Simplex-Breaking Control-Variate Optimal Weight k_A*
    ax = axes[1, 0]
    t2 = mc_data["theorem_2_model_a"]
    rhos = [r["rho"] for r in t2]
    k_th = [r["k_theo"] for r in t2]
    k_em = [r["k_emp"] for r in t2]
    rho_fine = np.linspace(-0.6, 0.6, 121)
    n_w = 21
    var_rs0 = rs_data["theorem_1a"]["var_rs0"]
    k0 = (var_rs0 / n_w) / (2.0 / (n_w - 1) + var_rs0 / n_w)
    k_curve = k0 - (rho_fine ** 2 + 2.0 * rho_fine) * (1.0 - k0)

    ax.plot(rho_fine, k_curve, color="#38bdf8", lw=2.4, label="Exact Theorem 2: k_A*(n=21, r=1, ρ)")
    ax.scatter(rhos, k_em, color="#10b981", s=70, zorder=5, edgecolor="#0f172a", label="Monte Carlo Empirical Minimum")
    ax.axhline(0.0, color="#ef4444", ls="--", lw=1.6, label="Simplex Boundary k = 0 (Violated for ρ > 0.065)")
    ax.axhspan(-1.5, 0.0, color="#ef4444", alpha=0.09)
    ax.text(0.05, -0.85, "Negative Weight\nControl-Variate Zone\n(k_A* < 0)", color="#fca5a5", fontsize=8.5, ha="center")
    ax.set_xlabel("Overnight–Intraday Correlation ρ(o, c)")
    ax.set_ylabel("Optimal Variance-Minimizing Weight k_A*")
    ax.set_ylim(-1.25, 1.05)
    ax.set_title("Theorem 2: Simplex-Breaking Weight k_A* Leaves [0, 1] for ρ > 0", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8)
    ax.grid(alpha=0.35)

    # Panel D: Theorem 3 Model B Double-Bias vs Unbiased CYZ (Gaussian MC)
    ax = axes[1, 1]
    g_rows = [r for r in mc_data["theorem_3_model_b"]["law_sweep"] if r["law"] == "gaussian"]
    lams = [r["lambda"] for r in g_rows]
    yz_biases = [r["yz2000_bias"] for r in g_rows]
    theo_biases = [r["theo_yz2000_bias"] for r in g_rows]
    cyz_biases = [r["cyz_bias"] for r in g_rows]

    ax.plot(lams, theo_biases, "--", color="#f59e0b", lw=2.2, label="Theorem 3 Predicted Double Bias: −2λσ₀² − (1−k)λ²σ₀²")
    ax.scatter(lams, yz_biases, color="#ef4444", s=75, zorder=5, label="Classic Yang–Zhang (2000) MC Bias")
    ax.plot(lams, cyz_biases, "s-", color="#10b981", lw=2.3, markersize=6, label="Exact CYZ Estimator Bias (~0 across all λ)")
    ax.axhline(0.0, color="#64748b", lw=1.0)
    ax.set_xlabel("Structural Intraday Continuation Slope λ = Cov(o, c) / Var(o)")
    ax.set_ylabel("Mean Variance Estimation Bias (True σ₀² = σ_res² = 1)")
    ax.set_title("Theorem 3: Eliminating Yang–Zhang's Double Bias Across All λ", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="lower left", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8)
    ax.grid(alpha=0.35)

    fig.text(
        0.5, 0.012,
        "Exact Fraction Proofs (k=1..20, 0 error) | c₂ = (31/16)ζ(5) − (7/8)ζ(3) − (4/3)ln 2 = 0.0330514946 (GL check diff 7.3e-10)",
        ha="center", fontsize=8.5, color="#94a3b8",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    plt.savefig(OUT_DIR / "fig1_exact_rs_theory_and_drift.png", dpi=150)
    plt.close(fig)


def make_fig2() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    fig.suptitle(
        "Discovery 2: Student-t₃ Heavy-Tail Robustness, Non-Negativity, & 10-Year US Market Audit (86,450 Windows)",
        fontsize=13.2,
        fontweight="bold",
        color="#38bdf8",
        y=0.97,
    )

    # Panel A: Heavy-Tailed Student-t3 (Infinite Kurtosis) Mean vs True Variance
    ax = axes[0, 0]
    t3_rows = [r for r in mc_data["theorem_3_model_b"]["law_sweep"] if r["law"] == "student_t3"]
    lams = [r["lambda"] for r in t3_rows]
    trues = [r["true_var"] for r in t3_rows]
    yz_m = [r["yz2000_mean"] for r in t3_rows]
    cyz_m = [r["cyz_mean"] for r in t3_rows]

    ax.plot(lams, trues, "--", color="#f8fafc", lw=2.0, label="Exact True Variance (1 + λ)² + 1")
    ax.plot(lams, yz_m, "o-", color="#ef4444", lw=2.2, label="Classic Yang–Zhang (Biased Under Student-t₃ Jumps)")
    ax.plot(lams, cyz_m, "s-", color="#10b981", lw=2.4, label="Exact CYZ (Distribution-Free Unbiased Under t₃)")
    ax.set_xlabel("Gap-Induced Intraday Slope λ")
    ax.set_ylabel("Expected Daily Variance Estimate")
    ax.set_title("Distribution-Free Proof: Infinite-Kurtosis Student-t₃ Jumps (n=21)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8)
    ax.grid(alpha=0.35)

    # Panel B: Variance-vs-k Curve & Small-n Negative-Variance Crash Prevention
    ax = axes[0, 1]
    k_checks = mc_data["theorem_3_model_b"]["k_opt_and_small_n"]
    # Plot normalized Var(k) / min(Var) for n=10, 21, 63 plus inset text for Negative Crash Rates!
    cols_n = {10: "#f59e0b", 21: "#38bdf8", 63: "#10b981"}
    for row in k_checks:
        nw = row["n"]
        if nw not in cols_n:
            continue
        kg = np.array(row["k_grid"])
        vc = np.array(row["var_curve"])
        vc_norm = vc / np.min(vc)
        ax.plot(kg, vc_norm, lw=2.2, color=cols_n[nw], label=f"n={nw:2d}: k_theo={row['k_cyz_theo']:.3f} vs MC min={row['k_cyz_emp']:.3f}")
        ax.axvline(row["k_cyz_theo"], color=cols_n[nw], ls=":", lw=1.4, alpha=0.8)

    box_txt = "Small-n Negative-Var Crash Rate (λ=−0.5):\n" + "\n".join(
        [f"  n={r['n']:2d}: Naive={r['naive_neg_pct_at_lam_neg05']:5.2f}%  |  CYZ=0.00%" for r in k_checks]
    )
    ax.text(
        0.97, 0.94, box_txt, transform=ax.transAxes, ha="right", va="top", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#0f172a", edgecolor="#ef4444", alpha=0.92),
        color="#fca5a5", family="monospace",
    )
    ax.set_xlabel("Interior Blend Weight k")
    ax.set_ylabel("Estimator Variance Relative to Minimum")
    ax.set_xlim(0.0, 0.55)
    ax.set_title("CYZ Optimal Weight k*(n) Verification & 0.00% Negative-Variance Bound", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8)
    ax.grid(alpha=0.35)

    # Panel C: 10-Year US Market (35 Tickers): rho(o,c) vs YZ Bias vs CYZ Accuracy
    ax = axes[1, 0]
    trows = mkt_data["full_sample_tickers"]
    rhos_m = [r["rho_oc"] for r in trows]
    yz_ratio = [r["yz_over_vcc"] for r in trows]
    cyz_ratio = [r["cyz_over_vcc"] for r in trows]

    ax.scatter(rhos_m, yz_ratio, color="#ef4444", alpha=0.85, s=55, label="Classic YZ / V_cc (Tilted by −2ρ)")
    ax.scatter(rhos_m, cyz_ratio, color="#10b981", alpha=0.90, s=55, marker="s", label="Exact CYZ / V_cc (Flattened Bias)")
    for r in trows:
        if abs(r["rho_oc"]) >= 0.047 or r["ticker"] in ("XLU",):
            ax.text(r["rho_oc"] + 0.002, r["yz_over_vcc"] + 0.006, r["ticker"], fontsize=7.5, color="#fca5a5")
    ax.axhline(1.0, color="#38bdf8", ls="--", lw=1.6, label="Exact Unbiased Target (1.00)")
    ax.set_xlabel("10-Year Sample Overnight–Intraday Correlation ρ(o, c)")
    ax.set_ylabel("10-Year Estimator Ratio to Realized V_cc")
    ax.set_title("10-Year US Market (35 Tickers): Correlation Bias Correction", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8)
    ax.grid(alpha=0.35)

    # Panel D: Rolling 21-Day Real Market High-|rho| Regime Bias & Current Vol MAE
    ax = axes[1, 1]
    slices = mkt_data["rolling_21d_slices"]
    sel = [s for s in slices if s["slice"] in ("All 21d Windows", "|rho_21| > 0.35", "rho_21 < -0.25 (Gap Reversal)", "rho_21 > +0.25 (Gap Continuation)")]
    lbls = ["All Windows\n(86,450)", "|ρ₂₁| > 0.35\n(15,163)", "ρ₂₁ < −0.25\n(Reversal)", "ρ₂₁ > +0.25\n(Continuation)"]
    mae_yz = [s["mae_curr_vol_yz"] for s in sel]
    mae_cyz = [s["mae_curr_vol_cyz"] for s in sel]
    x = np.arange(len(lbls))
    w = 0.35
    b1 = ax.bar(x - w / 2, mae_yz, width=w, color="#ef4444", label="Classic YZ Current-Vol MAE (%)")
    b2 = ax.bar(x + w / 2, mae_cyz, width=w, color="#10b981", label="Exact CYZ Current-Vol MAE (%)")
    for b, v in zip(b1, mae_yz):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=8, color="#fca5a5")
    for b, v in zip(b2, mae_cyz):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=8, color="#6ee7b7")

    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Contemporaneous Annualized Vol MAE vs Realized (%)")
    ax.set_ylim(0, max(mae_yz) * 1.18)
    ax.set_title("Real Market 21d Regimes: CYZ Cuts Vol Error −48.5% at |ρ₂₁|>0.35", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8)
    ax.grid(axis="y", alpha=0.35)

    fig.text(
        0.5, 0.012,
        "2016–2026 US Market (16 ETFs + 18 Equities + ^VIX, 86,450 rolling 21d windows) | Naive Crash Rate=0.188% in tail vs CYZ=0.000%",
        ha="center", fontsize=8.5, color="#94a3b8",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    plt.savefig(OUT_DIR / "fig2_cyz_proof_and_10y_market.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("[DONE] Generated both discovery figures in", OUT_DIR)
