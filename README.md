# Exact Closed-Form Moments of the Rogers–Satchell Estimator, All-Orders Odd-Zeta Laws, & Correlated Yang–Zhang (`CYZ`) Volatility Theorem

**Repository:** `https://github.com/Beardedfreedom/rogers-satchell-cyz-exact-moments`  
**Author:** Steven Sanders (Universal Dojo Mathematical Research Lab)  
**In Collaboration With:** Antigravity (Google DeepMind) · Session ID `9ae37a1e-0df8-4860-9e42-fdfbb16278b7`

---

## Releases & Papers

### Paper #2 (`v2.0.0`, December 2026): Odd-Zeta Cancellation, Elementary Möbius–IBP Proof, & Real-Drift $\mu^{-4}$ Asymptotic Termination

> **Scholarly Attribution & Priority Note (`v2.0.0`):** In foundational work overlooked in our `v1.0.0` note, **Perczak & Fiszeder** (*Statistical Review / Przegląd Statystyczny* 60(1), March 2013, DOI `10.59139/ps.2013.01.3`) and **Fiszeder & Perczak** (*Statistica Neerlandica* 67(4), Nov 2013, DOI `10.1111/stan.12017`) computed the exact small-drift variance Taylor coefficients through $c_8$ (eq. 25, including $c_0 = 1 - 4\ln 2 + \frac{7}{4}\zeta(3)$ and $c_2 = -\frac{4}{3}\ln 2 - \frac{7}{8}\zeta(3) + \frac{31}{16}\zeta(5)$) alongside auxiliary exponential-series formulas (eqs. 15–22, 54; D5, B2, B4–B10) whose rational combinations recombine algebraically into the unified odd-integer series. Building directly on Rogers & Satchell (1991), Perczak & Fiszeder (2013), and Fiszeder & Perczak (2013), Paper #2 establishes four new results:

1. **Self-Contained Elementary Möbius–IBP Proof (Theorem 1):** Direct three-step Möbius linearization and finite integration by parts with zero integral remainder proves the unified odd-integer variance series directly from the two-barrier Girsanov–reflection integral for every $\mu \in \mathbb{C}\setminus\{0\}$.
2. **All-Orders Odd-Zeta Purity & Three-Binomial Formula (Theorem 2):** Proves that for **every** integer order $m \ge 2$, every rational constant, $\ln 2$, and even Riemann zeta value $\zeta(2j)$ cancels identically:
   $$c_{2m} = \sum_{j=1}^{m+1} \gamma_{m,j}\,\lambda(2j+1), \qquad \gamma_{m,j} = \frac{(-1)^{m+j}}{2^{m-2}\,(m+2)!}\left[\binom{m-2}{j-1} - (5m+4)\binom{m-2}{j-2} - (m+1)(2m+1)\binom{m-2}{j-3}\right],$$
   where $\lambda(s) = (1-2^{-s})\zeta(s)$ and exact $n=1$ sum-rule nullification holds ($\sum_{j=1}^{m+1}\gamma_{m,j} = 0$).
3. **Exact Real-Drift $\mu^{-4}$ Asymptotic Termination (Theorem 3 & Remark 5.1):** For **real** drift $\mu \in \mathbb{R}$ ($|\mu| \ge 2$), every $O(\mu^{-2r})$ term for $r \ge 3$ vanishes identically, leaving Gaussian decay $R(\mu) = (\frac{1}{216} + \frac{1}{4\mu^2} - \frac{9}{32\mu^4})e^{-\frac{4}{9}\mu^2} + E_5(\mu)$ with $|E_5(\mu)| \le 0.04\,e^{-\frac{12}{25}\mu^2}$ (whereas on the imaginary axis, $\lim_{y\to\infty} y^6 e^{-y^2/2} F(iy) = -16$, $F(8i) \approx -5.3335\times 10^9$).
4. **Two-Term-Tail Hybrid Evaluator (Corollary 5.1):** Euler–Maclaurin $L^{-2} + L^{-4}$ tail gives a uniform truncation bound $< 8.63\times 10^{-21}$, `7.50e-17` max binary64 error on the tested `1,601`-point grid over $[0, 8]$ against 110-digit `Decimal`, and **`20.26 ± 5.04 us/eval`** vs **`11.60 ± 0.51 ms/eval`** (`573×` faster than a tested precomputed `56×56` 2D Gauss–Legendre baseline).

- Paper #2 Printable PDF: [`paper-2/Odd_Zeta_Cancellation_and_Exact_RS_Master_Identity_2026.pdf`](paper-2/Odd_Zeta_Cancellation_and_Exact_RS_Master_Identity_2026.pdf)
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

## Reproducing All Results (Pure Python `numpy` + `matplotlib` + Stdlib)

### Paper #2 (`paper-2/`)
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
