# Exact Closed-Form Moments of the Rogers–Satchell Estimator & Correlated Yang–Zhang (`CYZ`) Volatility Theorem

**Repository:** `https://github.com/Beardedfreedom/rogers-satchell-cyz-exact-moments`  
**Author:** Steven Sanders (Universal Dojo Mathematical Research Lab)  
**In Collaboration With:** Antigravity (Google DeepMind) · Session ID `9ae37a1e-0df8-4860-9e42-fdfbb16278b7`

---

## Core Discoveries

1. **Theorem 1A (Exact Apéry-Constant Variance of Rogers–Satchell 1991):**
   $$\operatorname{Var}(RS_1(0)) = 1 - 4\ln 2 + \frac{7}{4}\zeta(3) \approx 0.3310108582895087$$
2. **Theorem 1B (Exact $\zeta(5)$ Drift Curvature & Limit $\frac{1}{2}$):**
   $$c_2 = \frac{31}{16}\zeta(5) - \frac{7}{8}\zeta(3) - \frac{4}{3}\ln 2 \approx 0.0330514945790405, \qquad \lim_{|\mu|\to\infty}\operatorname{Var}(RS_1(\mu)) = \frac{1}{2}$$
3. **Lemma 1 & Theorem 2 (`Model A` Simplex-Breaking Weight):** Optimal weight $k_A^*(n, \rho, r) < 0$ for $\rho > 0$ via control-variate cancellation against $2V_{oc}$.
4. **Theorem 3 (Double-Bias Elimination & Exact Non-Negative Distribution-Free `CYZ` Estimator):**
   $$\widehat{\sigma}_{\text{CYZ}}^2(k) = V_o\!\left(1 + \frac{V_{oc}}{V_o}\right)^2 + \frac{n-2}{n-1}\!\left(k\,\hat{\sigma}_{\text{res}}^2 + (1-k)\,V_{RS}\right), \qquad k_{\text{CYZ}}^*(n) = \frac{\alpha_0 - 1}{\alpha_0 + \frac{n+2}{n-2}}$$
   achieves **0.000% negative-variance crashes**, **distribution-free unbiasedness** (verified under Gaussian, infinite-kurtosis Student-$t_3$, and skewed jump overnight laws), and **-48.5% volatility MAE reduction** across `86,450` rolling 21-day US market windows when $|\rho_{21}| > 0.35$.

## Reproducing All Results (Pure Python `numpy` + `matplotlib` + Stdlib)

```bash
python3 scripts/prove_exact_rs_constants.py
python3 scripts/verify_cyz_theorems.py
python3 scripts/empirical_10y_us_market_audit.py
python3 scripts/plot_discovery_figures.py
```

- Printable Paper PDF: [`Exact_Rogers_Satchell_and_CYZ_Theorem_2026.pdf`](Exact_Rogers_Satchell_and_CYZ_Theorem_2026.pdf)
- LaTeX Source: [`paper.tex`](paper.tex)
- Citation Metadata: [`CITATION.cff`](CITATION.cff)
