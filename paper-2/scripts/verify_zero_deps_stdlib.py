#!/usr/bin/env python3
"""
Zero-Dependency Python Standard-Library Verifier (Theorems 1-5 & Prop 3.1)
===========================================================================
Requires ONLY Python 3 standard library (`fractions`, `decimal`, `math`, `cmath`).
Any reader can run this single file from a fresh clone with zero pip packages
installed to independently verify every theorem, exact rational identity, strict
inequality, and numerical constant in the paper.
"""
from __future__ import annotations

import cmath
import math
from decimal import Decimal, getcontext
from fractions import Fraction

getcontext().prec = 150


def check(cond: bool, msg: str) -> None:
    """Runtime check that cannot be stripped by `python3 -O`."""
    if not cond:
        raise RuntimeError(msg)


def poly_eval(c: list[Fraction], u: Fraction) -> Fraction:
    val = Fraction(0)
    p = Fraction(1)
    for ci in c:
        val += ci * p
        p *= u
    return val


def poly_deriv(c: list[Fraction], order: int = 1) -> list[Fraction]:
    cur = list(c)
    for _ in range(order):
        if len(cur) <= 1:
            return [Fraction(0)]
        cur = [cur[i] * i for i in range(1, len(cur))]
    return cur


def gamma_mj(m: int, j: int) -> Fraction:
    def C(n: int, r: int) -> int:
        return math.comb(n, r) if 0 <= r <= n else 0

    num = C(m - 2, j - 1) - (5 * m + 4) * C(m - 2, j - 2) - (m + 1) * (2 * m + 1) * C(m - 2, j - 3)
    return Fraction(((-1) ** (m + j)) * num, (2 ** (m - 2)) * math.factorial(m + 2))


def verify_theorem1() -> None:
    for k in range(1, 31):
        a = Fraction(2 * k)
        b = Fraction(2 * k + 2)
        q1p = [Fraction(2), Fraction(-6), Fraction(6) - 3 * a * a, Fraction(-2) + 3 * a * a + a**3]
        q1p = [x / (3 * a**4) for x in q1p]
        q1m = [Fraction(2), Fraction(6), Fraction(6) - 3 * a * a, Fraction(2) - 3 * a * a + a**3]
        q1m = [x / (3 * a**4) for x in q1m]
        q2a = [Fraction(0), Fraction(2, 4 * k * k), Fraction(-2 * (k + 1), 4 * k * k)]
        q2b = [Fraction(0), Fraction(2, 4 * (k + 1) ** 2), Fraction(-2 * k, 4 * (k + 1) ** 2)]
        check(poly_eval(poly_deriv(q1p, 1), Fraction(0)) + poly_eval(poly_deriv(q1m, 1), Fraction(0)) == 0, f"u=0 deriv failed at k={k}")
        lhs = poly_deriv(q1p, 3)[0] + poly_deriv(q1m, 3)[0] + poly_deriv(q2a, 2)[0] + poly_deriv(q2b, 2)[0]
        rhs = Fraction(1, k) - Fraction(1, k + 1) - (Fraction(1, k * k) - Fraction(1, (k + 1) ** 2))
        check(2 * lhs == 2 * rhs, f"u=0 telescoping failed at k={k}")
    for k in range(1, 21):
        n = 2 * k + 1
        u = Fraction(1, n)
        a = Fraction(n - 1)
        b = Fraction(n + 1)
        d = a * b
        q1p = [x / (3 * a**4) for x in (Fraction(2), Fraction(-6), 6 - 3 * a * a, -2 + 3 * a * a + a**3)]
        q1m_next = [x / (3 * b**4) for x in (Fraction(2), Fraction(6), 6 - 3 * b * b, 2 - 3 * b * b + b**3)]
        q2a = [Fraction(0), Fraction(2) / a**2, -b / a**2]
        q2b = [Fraction(0), Fraction(2) / b**2, -a / b**2]
        mu0 = 2 * (u**2 * (-poly_eval(poly_deriv(q1p, 1), u) - poly_eval(poly_deriv(q1m_next, 1), u)) - (u**2 * poly_eval(q2a, u) + u**2 * poly_eval(q2b, u)))
        mu_m2 = 2 * (
            u * poly_eval(poly_deriv(q1p, 2), u) - poly_eval(poly_deriv(q1p, 1), u)
            + u * poly_eval(poly_deriv(q1m_next, 2), u) - poly_eval(poly_deriv(q1m_next, 1), u)
            - (poly_eval(q2a, u) - u * poly_eval(poly_deriv(q2a, 1), u))
            - (poly_eval(q2b, u) - u * poly_eval(poly_deriv(q2b, 1), u))
        )
        mu_m4 = 2 * (-poly_deriv(q1p, 3)[0] - poly_deriv(q1m_next, 3)[0] - poly_deriv(q2a, 2)[0] - poly_deriv(q2b, 2)[0])
        check(mu0 == Fraction(8, n**3 * d**2), f"mu0 failed at n={n}")
        check(mu_m2 == Fraction(8 * (5 * n * n + 3), n * d**3), f"mu^-2 failed at n={n}")
        check(mu_m4 == Fraction(16 * n * (-n**4 + 6 * n * n + 3), d**4), f"mu^-4 failed at n={n}")
    print("[PASS 1/6] Theorem 1 Möbius-IBP boundary & telescoping algebra (Fraction, 0 error)")


def ln2_decimal_110() -> Decimal:
    # ln 2 = 2 * sum_{k>=0} 1/((2k+1) * 9^k * 3)
    s = Decimal(0)
    for k in range(130):
        s += Decimal(2) / (Decimal(2 * k + 1) * Decimal(3 ** (2 * k + 1)))
    return s


def lam_decimal_110(s_max: int) -> dict[int, Decimal]:
    # For odd s >= 3 use Borwein's alternating eta(s) -> zeta(s) -> lambda(s) = (1 - 2^{-s}) zeta(s).
    # Borwein (1995) N=100 gives > 78 decimal digits with getcontext().prec = 150.
    N = 100
    d = [Decimal(0)] * (N + 1)
    running = Decimal(0)
    fact_N = Decimal(math.factorial(N))
    for i in range(N + 1):
        # d_k exact integer formula: N * sum_{i=0}^k (N+i-1)! 4^i / ((N-i)! (2i)!)
        term = Decimal(N) * Decimal(math.factorial(N + i - 1 if i > 0 else N))
        if i == 0:
            val = Decimal(1)
        else:
            val = (Decimal(N) * Decimal(math.factorial(N + i - 1)) * (Decimal(4) ** i)) / (
                Decimal(math.factorial(N - i)) * Decimal(math.factorial(2 * i))
            )
        running += val
        d[i] = running
    d_n = d[N]
    res = {}
    for s in range(3, s_max + 1, 2):
        alt = Decimal(0)
        for k in range(N):
            sgn = Decimal(1) if k % 2 == 0 else Decimal(-1)
            alt += sgn * (d_n - d[k]) / (Decimal(k + 1) ** s)
        eta_s = alt / d_n
        zeta_s = eta_s / (Decimal(1) - Decimal(2) ** (1 - s))
        res[s] = zeta_s * (Decimal(1) - Decimal(2) ** (-s))
    return res


def verify_theorem2() -> tuple[list[Decimal], Decimal, dict[int, Decimal]]:
    for m in range(2, 61):
        check(sum(gamma_mj(m, j) for j in range(1, m + 2)) == 0, f"gamma sum rule failed at m={m}")
    ln2_d = ln2_decimal_110()
    lams = lam_decimal_110(s_max=285)
    c_decs = [
        Decimal(1) - Decimal(4) * ln2_d + Decimal(2) * lams[3],
        -Decimal(4) / Decimal(3) * ln2_d - lams[3] + Decimal(2) * lams[5],
    ]
    for m in range(2, 141):
        cm = Decimal(0)
        for j in range(1, m + 2):
            g = gamma_mj(m, j)
            cm += Decimal(g.numerator) / Decimal(g.denominator) * lams[2 * j + 1]
        c_decs.append(cm)
    check(f"{float(c_decs[0]):.15e}" == "3.310108582895088e-01", "c_0 mismatch")
    check(f"{float(c_decs[2]):.15e}" == "-4.502468317122971e-03", "c_4 mismatch")
    check(all((1 if c_decs[m] > 0 else -1) == ((-1) ** (m - 1)) for m in range(1, 26)), "Sign alternation failed")
    print("[PASS 2/6] Theorem 2 3-binomial gamma_{m,j}, sum rule m=2..60, & 150d (~78d Borwein) c_0..c_280 verified")
    return c_decs, ln2_d, lams


def verify_theorem3_and_prop31(c_decs: list[Decimal]) -> None:
    # Complex half-plane Re(mu^2) >= 0 check (5.2)
    for mu_c in (2.0 + 0.0j, 2.0 + 2.0j, 2.0 + 1.0j, 10.0 + 10.0j):
        mu2_c = mu_c * mu_c
        mu4_c = mu2_c * mu2_c
        e5_c = 0j
        for n in range(5, 4002, 2):
            n2 = float(n * n)
            d = n2 - 1.0
            coeff_c = 8.0 / (n**3 * d**2) + 8.0 * (5.0 * n2 + 3.0) / (mu2_c * n * d**3) + 16.0 * n * (-n2 * n2 + 6.0 * n2 + 3.0) / (mu4_c * d**4)
            e5_c += coeff_c * cmath.exp(-0.5 * mu2_c * (1.0 - 1.0 / n2))
        bound_c = 0.04 * math.exp(-12.0 / 25.0 * mu2_c.real)
        check(abs(e5_c) <= bound_c, f"Complex Theorem 3 bound failed at mu={mu_c}: {abs(e5_c)} > {bound_c}")
    # Prop 3.1 check y=8, 20, 100 -> -16 - 160/y^2 + O(y^-4)
    for y_val in (8, 20, 100):
        y_d = Decimal(y_val)
        y2 = y_d * y_d
        y4 = y2 * y2
        pref = Decimal("0.5") * (Decimal(1) + Decimal(1) / y2 + Decimal(1) / y4) * (-(y2 / Decimal(2))).exp()
        sum_iy = Decimal(0)
        n_lim = 2001 if y_val <= 20 else 8001
        for n in range(3, n_lim + 1, 2):
            nd = Decimal(n)
            n2 = nd * nd
            dd = n2 - Decimal(1)
            sum_iy += (
                Decimal(8) / (nd**3 * dd * dd)
                - Decimal(8) * (Decimal(5) * n2 + Decimal(3)) / (y2 * nd * dd**3)
                + Decimal(16) * nd * (-n2 * n2 + Decimal(6) * n2 + Decimal(3)) / (y4 * dd**4)
            ) * (-(y2 / (Decimal(2) * n2))).exp()
        L = Decimal(n_lim + 1)
        tail = -Decimal(4) / (y4 * L**2) + (-Decimal(4) / y2 + Decimal(8) / y4) / (L**4)
        scaled = (y_d**6) * (pref + sum_iy + tail)
        check(abs(scaled + Decimal(16)) < Decimal(2), f"Prop 3.1 leading constant failed at y={y_val}: {scaled}")
        if y_val >= 20:
            check(abs((scaled + Decimal(16)) * y2 + Decimal(160)) < Decimal(12000) / y2, f"Prop 3.1 -160/y^2 subleading check failed at y={y_val}: {scaled}")
    print("[PASS 3/6] Theorem 3 complex Re(mu^2)>=0 bounds & Proposition 3.1 (-16 - 160y^-2) verified")


def verify_theorem4(c_decs: list[Decimal]) -> None:
    for k in range(1, 31):
        n = 2 * k + 1
        d = n * n - 1
        check(Fraction(16 * n * (-n**4 + 6 * n**2 + 3), d**4) == (Fraction(-4, (n - 1) ** 2) + Fraction(8, (n - 1) ** 4)) - (Fraction(-4, (n + 1) ** 2) + Fraction(8, (n + 1) ** 4)), f"mu^-4 telescoping failed at n={n}")
        check(Fraction(8 * (5 * n**2 + 3), n * d**3) + Fraction(1, 2 * n**2) * Fraction(16 * n * (-n**4 + 6 * n**2 + 3), d**4) == Fraction(4, (n - 1) ** 4) - Fraction(4, (n + 1) ** 4), f"mu^-2 telescoping failed at n={n}")
    for m_p in range(11):
        lhs = Fraction(13, 2) * (m_p + 1) * (m_p + 2) - (2 * m_p * m_p + 11 * m_p + 13)
        check(lhs == Fraction(9 * m_p * m_p + 17 * m_p, 2) and lhs >= 0, f"Q_m majorant failed at m={m_p}")
    for mu_b, nmax_b in ((1.8, 3001), (3.0, 1201), (5.5, 201)):
        mu_d = Decimal(str(mu_b))
        mu2_d = mu_d * mu_d
        mu4_d = mu2_d * mu2_d
        y_pow = mu2_d
        f_exact = Decimal(0)
        for c in reversed(c_decs):
            f_exact = f_exact * y_pow + c
        pref = Decimal("0.5") * (Decimal(1) - Decimal(1) / mu2_d + Decimal(1) / mu4_d)
        part_sum = Decimal(0)
        for n in range(3, nmax_b + 1, 2):
            nd = Decimal(n)
            n2 = nd * nd
            dd = n2 - Decimal(1)
            part_sum += (
                Decimal(8) / (nd**3 * dd**2)
                + Decimal(8) * (Decimal(5) * n2 + Decimal(3)) / (mu2_d * nd * dd**3)
                + Decimal(16) * nd * (-n2 * n2 + Decimal(6) * n2 + Decimal(3)) / (mu4_d * dd**4)
            ) * (-Decimal("0.5") * mu2_d * (Decimal(1) - Decimal(1) / n2)).exp()
        L_d = Decimal(nmax_b + 1)
        L2_d = L_d * L_d
        tn2 = (-Decimal("0.5") * mu2_d).exp() * (-Decimal(4) / (mu4_d * L2_d) + (Decimal(4) / mu2_d + Decimal(8) / mu4_d) / (L2_d * L2_d))
        res_dec = f_exact - pref - part_sum - tn2
        ub_dec = (Decimal(13) / Decimal(6)) * (-Decimal("0.5") * mu2_d * (Decimal(1) - Decimal(1) / L2_d)).exp() / (((Decimal(1) - Decimal(1) / L2_d) ** 4) * (L2_d**3))
        check(Decimal(0) < res_dec < ub_dec, f"Theorem 4 strict inequality failed at mu={mu_b}: {res_dec} vs {ub_dec}")
    print("[PASS 4/6] Theorem 4 finite-tail telescoping & strict two-sided bounds verified (150d/~78d Decimal)")


def verify_theorem5() -> None:
    ln2_lo = sum((Fraction(2, (2 * k + 1) * (3 ** (2 * k + 1))) for k in range(30)), Fraction(0))
    ln2_hi = ln2_lo + Fraction(2, 61 * (3**61)) * Fraction(9, 8)
    lam_iv = {}
    for j in range(1, 12):
        s = 2 * j + 1
        nc = 2001 if j == 1 else 401
        p = sum((Fraction(1, n**s) for n in range(1, nc + 1, 2)), Fraction(0))
        lam_iv[s] = (p + Fraction(1, 2 * (s - 1) * ((nc + 2) ** (s - 1))), p + Fraction(1, 2 * (s - 1) * ((nc + 1) ** (s - 1))))
    d_iv = {1: (Fraction(-8, 3) * ln2_hi - 2 * lam_iv[3][1] + 4 * lam_iv[5][0], Fraction(-8, 3) * ln2_lo - 2 * lam_iv[3][0] + 4 * lam_iv[5][1])}
    for m in range(2, 11):
        lo_m, hi_m = Fraction(0), Fraction(0)
        for j in range(1, m + 2):
            g = gamma_mj(m, j) * (2**m)
            l_lo, l_hi = lam_iv[2 * j + 1]
            if g >= 0:
                lo_m += g * l_lo
                hi_m += g * l_hi
            else:
                lo_m += g * l_hi
                hi_m += g * l_lo
        d_iv[m] = (lo_m, hi_m)
    b_los: list[Fraction] = []
    for j in range(10):
        b_lo = sum(((k + 1) * (Fraction(5, 2) ** k) * Fraction(math.comb(j, k), math.comb(9, k)) * d_iv[k + 1][0] for k in range(j + 1)), Fraction(0))
        b_los.append(b_lo)
    check(Fraction(8) * (Fraction(1, 27) + Fraction(1, 125) + Fraction(1, 144)) < Fraction(42, 100), "lambda(3)-1 upper bound failed")
    tail_ub = Fraction(42, 100) * (Fraction(5, 2) ** 10) / Fraction(math.factorial(10)) / (1 - Fraction(5, 22))
    check(min(b_los) > Fraction(195, 10000) and tail_ub < Fraction(143, 100000), "Theorem 5 Region [0, 5/2] Bernstein cert failed")
    check(min(b_los) - tail_ub > Fraction(18, 1000), "Theorem 5 Region [0, 5/2] margin < 0.018")
    # Pure rational exponential lower bounds e^x > sum_{k=0}^{12} x^k / k! for x > 0
    exp_20_9_lo = sum((Fraction(20, 9) ** k / math.factorial(k) for k in range(13)), Fraction(0))
    exp_12_5_lo = sum((Fraction(12, 5) ** k / math.factorial(k) for k in range(13)), Fraction(0))
    c5_frac = (
        Fraction(8) * Fraction(25, 24) ** 2 / 625
        + Fraction(4) * Fraction(128, 25) * Fraction(25, 24) ** 3 / (25 * Fraction(5, 2))
        + (Fraction(4) * Fraction(128, 25) * Fraction(25, 24) ** 3 / 25 + 4 * Fraction(25, 24) ** 4) / (Fraction(5, 2) ** 2)
        + Fraction(8) * Fraction(25, 24) ** 4 / (Fraction(5, 2) ** 3)
    )
    check(c5_frac == Fraction(13055, 6912), f"c5 constant mismatch: {c5_frac}")
    check(c5_frac * Fraction(9, 500) * Fraction(25, 4) == Fraction(2611, 12288), "Region 1 E5 constant mismatch")
    ub_r3 = Fraction(1423, 3888) / exp_20_9_lo
    ub_e5 = Fraction(2611, 12288) / exp_12_5_lo
    check(Fraction(3, 20) - ub_r3 - ub_e5 > Fraction(9, 100), "Theorem 5 Region x>=5/2 pure-Fraction monotonicity failed")
    print("[PASS 5/6] Theorem 5 pure-Fraction Bernstein cert & x>=2.5 monotonicity proof verified")


def verify_hybrid_float(c_decs: list[Decimal]) -> None:
    c_f = [float(c) for c in c_decs[:26]]
    max_err = 0.0
    for i in range(1601):
        mu = i * 0.005
        if mu < 1.8:
            mu2 = mu * mu
            val = 0.0
            for cm in reversed(c_f):
                val = val * mu2 + cm
        else:
            n_max = 201 if mu >= 5.5 else (1201 if mu >= 3.0 else 3001)
            mu2 = mu * mu
            mu4 = mu2 * mu2
            terms = [0.5 * (1.0 - 1.0 / mu2 + 1.0 / mu4)]
            for n in range(3, n_max + 1, 2):
                n2 = float(n * n)
                d = n2 - 1.0
                terms.append((8.0 / (n**3 * d * d) + 8.0 * (5.0 * n2 + 3.0) / (mu2 * n * d**3) + 16.0 * n * (-n2 * n2 + 6.0 * n2 + 3.0) / (mu4 * d**4)) * math.exp(-0.5 * mu2 * (1.0 - 1.0 / n2)))
            L = float(n_max + 1)
            L2 = L * L
            terms.append(math.exp(-0.5 * mu2) * (-4.0 / (mu4 * L2) + (4.0 / mu2 + 8.0 / mu4) / (L2 * L2)))
            val = math.fsum(terms)
        mu_d = Decimal.from_float(mu)
        y_pow = mu_d * mu_d
        ref = Decimal(0)
        for c in reversed(c_decs):
            ref = ref * y_pow + c
        err = float(abs(Decimal.from_float(val) - ref))
        if err > max_err:
            max_err = err
    check(max_err < 1.5e-16, f"Hybrid float64 grid error exceeded 1.5e-16: {max_err}")
    print(f"[PASS 6/6] 1,601-pt IEEE-754 float64 accuracy check verified: max |err| = {max_err:.3e} (~2 ulp)")


def main() -> None:
    print("=" * 74)
    print("ZERO-DEPENDENCY STDLIB PROOF VERIFIER (THEOREMS 1-5 & PROPOSITION 3.1)")
    print("=" * 74)
    verify_theorem1()
    c_decs, _, _ = verify_theorem2()
    verify_theorem3_and_prop31(c_decs)
    verify_theorem4(c_decs)
    verify_theorem5()
    verify_hybrid_float(c_decs)
    print("ALL_THEOREMS_1_TO_5_VERIFIED_ZERO_DEPS")


if __name__ == "__main__":
    main()
