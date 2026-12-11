# Exact Closed-Form Moments of the Rogers–Satchell Estimator, Three-Binomial Odd-Zeta Laws, & Correlated Yang–Zhang (`CYZ`) Volatility Theorem

**Repository:** `https://github.com/Beardedfreedom/rogers-satchell-cyz-exact-moments`  
**Author:** Steven Sanders (Universal Dojo Mathematical Research Lab)  
**Pre-Submission Verification & Drafting Aids:** Antigravity (Google DeepMind) · Automated Adversarial Audits: OpenAI Codex CLI (`gpt-6.2-sol`) & Anthropic Claude Code CLI (`claude-opus-5-5`)

---

## Releases & Papers

### Paper #2 (`v2.2.0`, December 2026): Elementary Möbius–IBP Proof, Three-Binomial Odd-Zeta Resummation, Global Strict Monotonicity, & Exact Finite-Tail Bounds

> **Scholarly Attribution & Priority Note:** In foundational work overlooked in our `v1.0.0` preprint, **Perczak & Fiszeder** (*Statistical Review / Przegląd Statystyczny* 60(1), pp. 39–62, March 2013, DOI `10.59139/ps.2013.01.3`) and **Fiszeder & Perczak** (*Statistica Neerlandica* 67(4), pp. 456–481, Nov 2013 / online Aug 2013, DOI `10.1111/stan.12017`) derived the exact small-drift variance Taylor coefficients through $c_8$ (eq. 25) alongside auxiliary exponential-series formulas (eqs. 15–22, 54; D5, B2, B4–B10) and all-orders Appendix B sums. Building directly on Rogers & Satchell (1991), Perczak & Fiszeder (2013), and Fiszeder & Perczak (2013), Paper #2 (`v2.2.0`) establishes:

1. **Self-Contained Elementary Möbius–IBP Proof (Theorem 1):** Direct three-step Möbius linearization and zero-remainder integration by parts yields the unified odd-integer series representation $F(\mu)$ directly from Lemma 1 ($F$ entire even on $\mathbb{C}$, equal to $\operatorname{Var}(RS_1(\mu))$ for $\mu \in \mathbb{R}$, with removable singularity at $\mu=0$).
2. **Closed-Form Three-Binomial Odd-Zeta Resummation (Theorem 2):** Proves $c_{2m} = \sum_{j=1}^{m+1}\gamma_{m,j}\lambda(2j+1) \in \operatorname{span}_{\mathbb{Q}}\{\lambda(2j+1)\}$ for every $m \ge 2$ via `[(1-z)^{m-2}p_m(z)]_{z=1} = 0` with explicit 3-binomial weights $\gamma_{m,j}$ and exact $n=1$ sum rule $\sum_{j=1}^{m+1}\gamma_{m,j} = 0$.
3. **Half-Plane Bounds, Poincaré Termination & Imaginary-Axis Growth (Theorem 3, Corollary 3.1, Proposition 3.1):** Proves $|E_5(\mu)| \le 0.04\,e^{-\frac{12}{25}\operatorname{Re}(\mu^2)}$ for $|\mu|\ge 2, \operatorname{Re}(\mu^2)\ge 0$ (Poincaré termination on rays $\operatorname{Re}(\mu^2) > 0$) and rigorously proves $y^6 e^{-y^2/2} F(iy) = -16 - 160y^{-2} + O(y^{-4})$ as $y\to\infty$.
4. **Exact Finite-Tail Telescoping & Strict Two-Sided Bound (Theorem 4):** Proves $0 < \sum_{\text{odd }n > N_{\max}} S_n(\mu) - T_N^{(2)}(\mu) < \frac{13}{6}\frac{e^{-\frac{\mu^2}{2}(1-L^{-2})}}{(1-L^{-2})^4 L^6}$ for every real $\mu \neq 0$ and odd $N_{\max} \ge 3$ ($L=N_{\max}+1$), certifying truncation errors `< 8.62e-21` across the three hybrid evaluator branches with observed IEEE-754 float64 accuracy within `~2 ulp` (`<= 1.11e-16` across independent implementations).
5. **Global Strict Monotonicity & Exact Variance Range (Theorem 5 & Corollary 5.1):** Combines a pure `fractions.Fraction` rational-interval Bernstein certificate on $x = \mu^2/2 \in [0, 5/2]$ (`b_0..b_9 >= 0.019522 > 0.0195` vs. `< 0.00143` tail) with uniform series derivative bounds on $[5/2, \infty)$ (`x^2 Phi'(x) > 0.09106 > 0.09`) to prove $\frac{d}{d\mu}\operatorname{Var}(RS_1(\mu)) > 0$ for all $\mu > 0$, pinning the exact global Yang–Zhang parameter range $\alpha(\mu) \in [2 - 4\ln 2 + \frac{7}{4}\zeta(3),\ \frac{3}{2})$.

- Paper #2 Printable PDF (`v2.2.0`): [`paper-2/Odd_Zeta_Cancellation_and_Exact_RS_Master_Identity_2026.pdf`](paper-2/Odd_Zeta_Cancellation_and_Exact_RS_Master_Identity_2026.pdf)
- Paper #2 LaTeX Source: [`paper-2/paper2.tex`](paper-2/paper2.tex)

---

### Paper #1 (`v1.0.0`, December 8, 2026): Exact Closed-Form Constant, Drift Curvature, & Correlated Yang–Zhang (`CYZ`) Volatility Theorem

1. **Theorem 1A (Exact Apéry-Constant Variance of Rogers–Satchell 1991):**
   $$\operatorname{Var}(RS_1(0)) = 1 - 4\ln 2 + \frac{7}{4}\zeta(3) \approx 0.3310108582895087$$
2. **Theorem 1B (Exact $\zeta(5)$ Drift Curvature & Limit $\frac{1}{2}$):**
   $$c_2 = \frac{31}{16}\zeta(5) - \frac{7}{8}\zeta(3) - \frac{4}{3}\ln 2 \approx 0.0330514945790405, \qquad \lim_{|\mu|\to\infty}\operatorname{Var}(RS_1(\mu)) = \frac{1}{2}$$
3. **Lemma 1 & Theorem 2 (`Model A` Simplex-Breaking Weight):** Optimal weight $k_A^*(n, \rho, r) < 0$ for $\rho > 0$ via control-variate cancellation against $2V_{oc}$.
4. **Theorem 3 (Double-Bias Elimination & Exact Non-Negative Distribution-Free `CYZ` Estimator):**
   $$\widehat{\sigma}_{\text{CYZ}}^2(k) = V_o\!\left(1 + \frac{V_{oc}}{V_o}\right)^2 + \frac{n-2}{n-1}\!\left(k\,\hat{\sigma}_{\text{res}}^2 + (1-k)\,V_{RS}\right), \qquad k_{\text{CYZ}}^*(n) = \frac{\alpha_0 - 1}{\alpha_0 + \frac{n+2}{n-2}}$$
   achieves **0.000% negative-variance crashes**, **distribution-free unbiasedness** (verified under Gaussian, infinite-kurtosis Student-$t_3$, and skewed jump overnight laws), and **-48.5% volatility MAE reduction** across `86,450` rolling 21-day US market windows when $|\rho_{21}| > 0.35$.

- Paper #1 Printable PDF: [`Exact_Rogers_Satchell_and_CYZ_Theorem_2026.pdf`](Exact_Rogers_Satchell_and_CYZ_Theorem_2026.pdf)
- Paper #1 LaTeX Source: [`paper.tex`](paper.tex)
- Citation Metadata: [`CITATION.cff`](CITATION.cff)

---

## Reproducing All Results

### Paper #2 Zero-Dependency Stdlib Verifier (Pure Python 3 Stdlib, `-O`-Safe)
Verify every theorem, pure-`Fraction` Bernstein monotonicity certificate, Borwein `150d` `Decimal` bound, Proposition 3.1 imaginary-axis limit, Theorem 4 strict inequality, and 1,601-pt float64 grid with zero `pip` installs:
```bash
python3 -O -B -IS paper-2/scripts/verify_zero_deps_stdlib.py
```

### Paper #2 Full Verification, Monte Carlo & Plotting (`numpy` + `matplotlib`)
```bash
python3 paper-2/scripts/prove_odd_zeta_master_theorem.py
python3 paper-2/scripts/plot_odd_zeta_master.py
```

### Paper #1 (root)
```bash
python3 scripts/prove_exact_rs_constants.py
python3 scripts/verify_cyz_theorems.py
python3 scripts/empirical_10y_us_market_audit.py
python3 scripts/plot_discovery_figures.py
```
