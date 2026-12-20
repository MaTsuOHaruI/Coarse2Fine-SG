import numpy as np
from .config import LOG_WIDTHS, SIEVES


def emd(p_true, p_pred, form: str = "left") -> float:
    """Eq. (1): log-weighted EMD between cumulative curves (11 values each). Lower is better, range [0, 500].

    form: how |difference| is integrated over log10(size).
        "left" uses the value at the left sieve of each interval (default; reproduces the
        organisers' reference scores 102.0 and 89.9), "right" the right sieve,
        "trapezoid" the average of both.
    """
    d = np.abs(np.asarray(p_true, float) - np.asarray(p_pred, float))
    if form == "left":
        h = d[:10]
    elif form == "right":
        h = d[1:]
    elif form == "trapezoid":
        h = 0.5 * (d[:-1] + d[1:])
    else:
        raise ValueError(f"unknown form: {form}")
    return float((h * LOG_WIDTHS).sum())


def mean_emd(P_true, P_pred, form: str = "left") -> float:
    """Mean EMD over several soils. In: two (n_soils, 11) arrays in percent."""
    P_true, P_pred = np.atleast_2d(np.asarray(P_true, float)), np.atleast_2d(np.asarray(P_pred, float))
    return float(np.mean([emd(t, p, form) for t, p in zip(P_true, P_pred)]))


def clean_curve(p) -> np.ndarray:
    """Force [0,100], monotone, 100 at 200 mm."""
    p = np.clip(np.asarray(p, float), 0, 100)
    p = np.maximum.accumulate(p)
    p[-1] = 100.0
    return p


def d_value(p, q_pct: float):
    """Size D_q [mm] at which the cumulative curve reaches q percent passing (D10: q = 10).

    p: (11,) curve in percent, SIEVES order. It is made monotone first (running maximum).
    Rule (fixed Dec 20, before any D-value result was seen):
      - i = first sieve with P[i] >= q. Between sieves i-1 and i, D_q is interpolated linearly in
        log10(size): exact at a sieve, and on a flat stretch it takes the smallest size.
      - If P(0.002 mm) >= q already (i = 0), D_q lies below the smallest sieve and cannot be read off
        the curve: it is censored, clipped to 0.002 mm.
    Out: (D_q in mm, censored: bool).
    """
    P = np.maximum.accumulate(np.asarray(p, float))
    i = int(np.argmax(P >= q_pct)) if (P >= q_pct).any() else len(P) - 1
    if i == 0:
        return float(SIEVES[0]), True
    lo, hi = np.log10(SIEVES[i - 1]), np.log10(SIEVES[i])
    t = (q_pct - P[i - 1]) / (P[i] - P[i - 1])          # P[i] > P[i-1] here, since P[i-1] < q <= P[i]
    return float(10 ** (lo + t * (hi - lo))), False
