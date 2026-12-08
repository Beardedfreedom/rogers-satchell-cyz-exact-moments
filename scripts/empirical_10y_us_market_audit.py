#!/usr/bin/env python3
"""
Step 3: 10-Year Real US Market Empirical Audit (34 Tickers, 2016-2026)
=======================================================================
Audits C2C, Classic Yang-Zhang (2000), Naive Correlated YZ, and Exact CYZ across:
  - 16 zero-survivorship US Sector/Broad/Bond/Commodity ETFs
  - 18 liquid US large-cap & mid-cap equities
in `data/market_data_10y.npz` (or supply `--data-dir`).

Evaluates:
  1. Full-sample overnight-intraday correlation rho(o,c), Model-B slope lambda = V_oc/V_o,
     OHLC structural identifiability Delta = V_c - V_RS vs lambda^2 * V_o, and V_cc ratios.
  2. Rolling 21-day negative-variance failure rate (Naive Corr YZ vs Exact CYZ = 0.00%).
  3. Rolling 21-day bias & next-21-day out-of-sample QLIKE / MSE unconditionally and conditioned
     on high overnight-intraday correlation regimes (|rho_21| > 0.25 and > 0.35).
  python3 scripts/empirical_10y_us_market_audit.py --data-dir ./data
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import numpy as np

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_DATA_DIR = BASE_DIR / "data"

LN2 = math.log(2.0)
ZETA3 = 1.2020569031595942
VAR_RS0 = 1.0 - 4.0 * LN2 + 1.75 * ZETA3  # 0.3310108582895087
ALPHA0 = 1.0 + VAR_RS0                     # 1.3310108582895087


def qlike(true_v: np.ndarray, pred_v: np.ndarray) -> float:
    """Patton (2011) strictly consistent volatility forecast QLIKE loss."""
    p = np.maximum(pred_v, 1e-10)
    t = np.maximum(true_v, 1e-10)
    return float(np.mean(t / p - np.log(t / p) - 1.0))


def main() -> None:
    ap = argparse.ArgumentParser(description="10-Year US Market CYZ vs YZ Audit")
    ap.add_argument("--data-dir", type=pathlib.Path, default=DEFAULT_DATA_DIR, help="Directory containing market_data_10y.npz and market_meta.json")
    args = ap.parse_args()

    npz_path = args.data_dir / "market_data_10y.npz"
    meta_path = args.data_dir / "market_meta.json"
    if not npz_path.exists():
        print(f"Data archive not found at {npz_path}. Supply --data-dir pointing to an OHLCV .npz cache or inspect pre-computed results/empirical_10y_audit.json.")
        sys.exit(0)

    d = np.load(npz_path, allow_pickle=True)
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    O, H, L, C = d["open"], d["high"], d["low"], d["close"]
    tickers = [str(x) for x in (meta.get("tickers") or d["tickers"])]

    log_o = np.log(O[1:] / C[:-1])
    log_c = np.log(C[1:] / O[1:])
    log_u = np.log(H[1:] / O[1:])
    log_d = np.log(L[1:] / O[1:])
    rs = log_u * (log_u - log_c) + log_d * (log_d - log_c)
    cc = log_o + log_c

    T, N = log_o.shape
    n_full = T
    k_yz_full = 0.34 / (1.34 + (n_full + 1) / (n_full - 1))
    k_cyz_full = VAR_RS0 / (ALPHA0 + (n_full + 2) / (n_full - 2))

    # 1. Full-sample 10y ticker table
    ticker_rows = []
    for j, tk in enumerate(tickers):
        o, c, r, tot = log_o[:, j], log_c[:, j], rs[:, j], cc[:, j]
        vo = float(np.var(o, ddof=1))
        vc = float(np.var(c, ddof=1))
        vrs = float(np.mean(r))
        vcc = float(np.var(tot, ddof=1))
        voc = float(np.cov(o, c, ddof=1)[0, 1])
        rho = voc / math.sqrt(max(1e-14, vo * vc))
        lam = voc / max(1e-14, vo)

        yz = vo + k_yz_full * vc + (1.0 - k_yz_full) * vrs
        naive_c = vo + 2.0 * voc + k_yz_full * vc + (1.0 - k_yz_full) * vrs
        s_res = ((n_full - 1.0) / (n_full - 2.0)) * max(0.0, vc - (voc * voc) / max(1e-14, vo))
        cyz = vo * ((1.0 + lam) ** 2) + ((n_full - 2.0) / (n_full - 1.0)) * (k_cyz_full * s_res + (1.0 - k_cyz_full) * vrs)

        # Structural identifiability check: Delta = V_c - V_RS vs Model B pred (lam^2 * V_o)
        delta_ident = vc - vrs
        model_b_pred = (lam ** 2) * vo

        ticker_rows.append({
            "ticker": tk,
            "ann_vol_c2c_pct": round(math.sqrt(vcc * 252.0) * 100.0, 2),
            "rho_oc": round(rho, 4),
            "lambda": round(lam, 4),
            "yz_over_vcc": round(yz / vcc, 4),
            "cyz_over_vcc": round(cyz / vcc, 4),
            "yz_abs_err_pct": round(abs(yz / vcc - 1.0) * 100.0, 3),
            "cyz_abs_err_pct": round(abs(cyz / vcc - 1.0) * 100.0, 3),
            "delta_vs_vrs_pct": round(delta_ident / max(1e-12, vc) * 100.0, 2),
            "model_b_pred_pct": round(model_b_pred / max(1e-12, vc) * 100.0, 2),
        })

    # Print summary for high-|rho| tickers (|rho| >= 0.04)
    high_rho_tickers = [r for r in ticker_rows if abs(r["rho_oc"]) >= 0.04]
    print(f"=== FULL 10-YEAR AUDIT ({N} TICKERS x {T} DAYS) ===")
    print(f"Mean |err vs V_cc| (all {N}): YZ={np.mean([r['yz_abs_err_pct'] for r in ticker_rows]):.2f}% vs CYZ={np.mean([r['cyz_abs_err_pct'] for r in ticker_rows]):.2f}%")
    if high_rho_tickers:
        print(f"High-|rho| tickers (|rho|>=0.04, count={len(high_rho_tickers)}):")
        for r in sorted(high_rho_tickers, key=lambda x: abs(x["rho_oc"]), reverse=True):
            print(f"  {r['ticker']:6s} rho={r['rho_oc']:+.4f} lam={r['lambda']:+.4f} | YZ/Vcc={r['yz_over_vcc']:.4f} vs CYZ/Vcc={r['cyz_over_vcc']:.4f}")

    # 2. Rolling 21-day Windows Audit + Forward Next-21-Day Realized Variance OOS Test
    w = 21
    k_yz21 = 0.34 / (1.34 + (w + 1) / (w - 1))
    k_cyz21 = VAR_RS0 / (ALPHA0 + (w + 2) / (w - 2))

    # Vectorized rolling statistics across all tickers cleanly using sliding_window_view
    from numpy.lib.stride_tricks import sliding_window_view
    # Shape: (T - w + 1, N, w)
    O_w = sliding_window_view(log_o, w, axis=0)
    C_w = sliding_window_view(log_c, w, axis=0)
    RS_w = sliding_window_view(rs, w, axis=0)
    CC_w = sliding_window_view(cc, w, axis=0)

    # Current window [t-w+1..t] vs non-overlapping next window [t+1..t+w]
    n_win = O_w.shape[0] - w
    O_cur, C_cur, RS_cur, CC_cur = O_w[:n_win], C_w[:n_win], RS_w[:n_win], CC_w[:n_win]
    CC_fwd = CC_w[w:]

    V_o = np.var(O_cur, axis=2, ddof=1)
    V_c = np.var(C_cur, axis=2, ddof=1)
    mo = np.mean(O_cur, axis=2, keepdims=True)
    mc = np.mean(C_cur, axis=2, keepdims=True)
    V_oc = np.sum((O_cur - mo) * (C_cur - mc), axis=2) / (w - 1)
    V_rs = np.mean(RS_cur, axis=2)
    V_cc_cur = np.var(CC_cur, axis=2, ddof=1)
    V_cc_fwd = np.var(CC_fwd, axis=2, ddof=1)

    rho_21 = V_oc / np.sqrt(np.maximum(1e-18, V_o * V_c))
    lam_21 = V_oc / np.maximum(1e-14, V_o)
    s_res_21 = ((w - 1.0) / (w - 2.0)) * np.maximum(0.0, V_c - (V_oc ** 2) / np.maximum(1e-14, V_o))

    est_c2c = V_cc_cur
    est_yz = V_o + k_yz21 * V_c + (1.0 - k_yz21) * V_rs
    est_naive = V_o + 2.0 * V_oc + k_yz21 * V_c + (1.0 - k_yz21) * V_rs
    est_cyz = V_o * ((1.0 + lam_21) ** 2) + ((w - 2.0) / (w - 1.0)) * (k_cyz21 * s_res_21 + (1.0 - k_cyz21) * V_rs)

    # Flatten across all rolling ticker-windows (~80,000+ points)
    total_obs = est_cyz.size
    naive_neg_rate_pct = float(np.mean(est_naive < 0.0)) * 100.0
    cyz_neg_rate_pct = float(np.mean(est_cyz < 0.0)) * 100.0
    # Wait also check extreme negative correlation tail where rho < -0.35:
    neg_tail_mask = rho_21 < -0.35
    naive_neg_rate_tail_pct = float(np.mean(est_naive[neg_tail_mask] < 0.0)) * 100.0 if np.any(neg_tail_mask) else 0.0

    def summarize_slice(name: str, mask: np.ndarray) -> dict:
        v_true = V_cc_fwd[mask]
        v_cur = V_cc_cur[mask]
        c2c_m = est_c2c[mask]
        yz_m = est_yz[mask]
        nai_m = est_naive[mask]
        cyz_m = est_cyz[mask]
        return {
            "slice": name,
            "count": int(np.sum(mask)),
            "in_sample_ratio_yz_to_vcc": round(float(np.mean(yz_m) / np.mean(v_cur)), 4),
            "in_sample_ratio_cyz_to_vcc": round(float(np.mean(cyz_m) / np.mean(v_cur)), 4),
            "naive_neg_pct": round(float(np.mean(nai_m < 0.0)) * 100.0, 3),
            "cyz_neg_pct": round(float(np.mean(cyz_m < 0.0)) * 100.0, 4),
            "qlike_c2c": round(qlike(v_true, c2c_m), 5),
            "qlike_yz2000": round(qlike(v_true, yz_m), 5),
            "qlike_cyz": round(qlike(v_true, cyz_m), 5),
            "mae_vol_ann_pct_yz": round(float(np.mean(np.abs(np.sqrt(yz_m * 252.0) - np.sqrt(v_true * 252.0))) * 100.0), 3),
            "mae_vol_ann_pct_cyz": round(float(np.mean(np.abs(np.sqrt(cyz_m * 252.0) - np.sqrt(v_true * 252.0))) * 100.0), 3),
            "mae_curr_vol_yz": round(float(np.mean(np.abs(np.sqrt(yz_m * 252.0) - np.sqrt(v_cur * 252.0))) * 100.0), 3),
            "mae_curr_vol_cyz": round(float(np.mean(np.abs(np.sqrt(cyz_m * 252.0) - np.sqrt(v_cur * 252.0))) * 100.0), 3),
        }

    all_mask = np.ones_like(rho_21, dtype=bool)
    hi25_mask = np.abs(rho_21) > 0.25
    hi35_mask = np.abs(rho_21) > 0.35
    neg25_mask = rho_21 < -0.25
    pos25_mask = rho_21 > 0.25

    slices = [
        summarize_slice("All 21d Windows", all_mask),
        summarize_slice("|rho_21| > 0.25", hi25_mask),
        summarize_slice("|rho_21| > 0.35", hi35_mask),
        summarize_slice("rho_21 < -0.25 (Gap Reversal)", neg25_mask),
        summarize_slice("rho_21 > +0.25 (Gap Continuation)", pos25_mask),
    ]

    print(f"\n=== ROLLING 21-DAY AUDIT ({total_obs:,} WINDOWS) ===")
    print(f"Negative-Variance Crashes: Naive={naive_neg_rate_pct:.3f}% (in rho<-0.35 tail: {naive_neg_rate_tail_pct:.3f}%) | CYZ={cyz_neg_rate_pct:.4f}%")
    for sl in slices:
        print(
            f"  {sl['slice']:34s} (n={sl['count']:6d}) | "
            f"InSampleRatio YZ={sl['in_sample_ratio_yz_to_vcc']:.4f} CYZ={sl['in_sample_ratio_cyz_to_vcc']:.4f} | "
            f"OOS QLIKE: C2C={sl['qlike_c2c']:.4f} YZ={sl['qlike_yz2000']:.4f} CYZ={sl['qlike_cyz']:.4f} | "
            f"CurrVol MAE: YZ={sl['mae_curr_vol_yz']:.2f}% CYZ={sl['mae_curr_vol_cyz']:.2f}%"
        )

    out = {
        "universe": {"n_tickers": N, "n_days": T, "total_rolling_21d_windows": total_obs},
        "full_sample_tickers": ticker_rows,
        "negative_variance_audit": {
            "naive_all_neg_pct": round(naive_neg_rate_pct, 4),
            "naive_tail_rho_lt_neg35_neg_pct": round(naive_neg_rate_tail_pct, 4),
            "cyz_all_neg_pct": round(cyz_neg_rate_pct, 6),
        },
        "rolling_21d_slices": slices,
    }
    p = OUT_DIR / "empirical_10y_audit.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved Step 3 10-year US market audit to {p}")


if __name__ == "__main__":
    main()
