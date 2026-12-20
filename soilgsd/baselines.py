# Baseline predictors. Each returns one curve of 11 percentages.

import numpy as np

from soilgsd.config import N_SIEVES, SIEVES


# Organisers' constant baseline: equal mass in each of the 11 size classes,
# i.e. [9.09, 18.18, ..., 100.0]. Scores 102.0 on the training labels.
# The organisers do not publish the curve itself. We picked this one because it
# is the simple constant that reproduces their reported 102.0 (measured 102.02);
# a straight line from 0 gives 95.7 and does not match.
def constant_curve():
    return 100.0 * np.arange(1, N_SIEVES + 1) / N_SIEVES


# Mean of the training curves, sieve by sieve. Pass training-fold soils only.
# In: (n_soils, 11) percent. Out: (11,) percent.
def mean_curve(P_train_pct):
    return np.asarray(P_train_pct, dtype=float).mean(axis=0)


WEIBULL_LOG10_LAM_BOUNDS = (-5.0, 3.0)        # lambda from 1e-5 mm to 1000 mm
WEIBULL_LOG_K_BOUNDS = (np.log(0.02), np.log(20.0))


# Weibull cumulative curve P(x) = 100 (1 - exp(-(x / lam)^k)) at the 11 sieves, with P(200) = 100.
# In: theta = (log10 lam [mm], log k). Out: (11,) percent.
def weibull_curve(theta):
    lam, k = 10.0 ** theta[0], np.exp(theta[1])
    P = 100.0 * (1.0 - np.exp(-(SIEVES / lam) ** k))
    P[-1] = 100.0
    return P


# Least-squares Weibull fit to one curve on the 10 sieves below 200 mm, in (log10 lam, log k), bounded.
# Two starts (k = 0.3 and 1; lam at the curve's D63.2, censored values clipped to 0.002 mm), best kept.
# In: (11,) percent. Out: (theta (2,), converged: bool).
def fit_weibull(P):
    from scipy.optimize import least_squares
    from soilgsd.metrics import d_value
    P = np.asarray(P, float)
    lam0 = np.clip(np.log10(d_value(P, 100.0 * (1 - np.exp(-1.0)))[0]), *WEIBULL_LOG10_LAM_BOUNDS)
    lo, hi = zip(WEIBULL_LOG10_LAM_BOUNDS, WEIBULL_LOG_K_BOUNDS)
    best = None
    for k0 in (0.3, 1.0):
        r = least_squares(lambda th: weibull_curve(th)[:-1] - P[:-1], [lam0, np.log(k0)], bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    return best.x, bool(best.status > 0)


# GRAI-style direct regression to two Weibull parameters. Each training curve is reduced to its
# least-squares (log10 lam, log k); StandardScaler + Ridge map the soil features to them. Everything is
# fitted on the training fold only.
# In: X_train (n, d) features, C_train (n, 11) percent. Out: predict(x) for one (d,) vector -> (11,) curve.
# predict.n_failed: number of training fits that did not converge (kept anyway).
def weibull_regression(X_train, C_train, alpha=10.0):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from soilgsd.metrics import clean_curve
    fits = [fit_weibull(c) for c in np.asarray(C_train, float)]
    T = np.stack([th for th, _ in fits])
    sc = StandardScaler().fit(X_train)
    head = Ridge(alpha=alpha).fit(sc.transform(X_train), T)

    def predict(x):
        th = np.ravel(head.predict(sc.transform(np.atleast_2d(x))))
        return clean_curve(weibull_curve(th))
    predict.n_failed = sum(not ok for _, ok in fits)
    return predict


# Curve from SAM grain measurements alone, no learned part.
def sam_only(*args, **kwargs):
    raise NotImplementedError("TODO: SAM-only baseline")


# ---- SAM coarse grains with a Rosin-Rammler or Swebrec tail into the fines (no learned part) ----
# The whole-curve mass CDF F is fitted to the grains of d_c and up only, by mass-weighted maximum
# likelihood of the distribution truncated at d_c (grains below d_c are not measured):
#     log L = sum_g w_g [log f(b_g) - log(1 - F(d_c))],   w_g = m_g / sum m.
# Then P(x_i) = 100 F(x_i) on every sieve, P(200) = 100: the coarse shape is extrapolated into the fines.
#   Rosin-Rammler  F = 1 - exp(-(x / x0)^n)
#   Swebrec        F = 1 / (1 + (ln(xmax / x) / ln(xmax / x50))^b)  for x < xmax, else 1
# Swebrec parametrisation keeps xmax > largest grain (xmax = gmax (1 + e^u)), x50 < xmax
# (ln(xmax / x50) = e^s) and b > 1 (b = 1 + e^v). b > 1 keeps the density finite at xmax; with b < 1 the
# likelihood is unbounded as xmax approaches the largest grain.
TAIL_MIN_GRAINS = 3                                  # fewer grains than this: no fit (2 parameters + 1)
RR_BOUNDS = ((np.log(1e-4), np.log(1e4)), (np.log(0.05), np.log(20.0)))       # log x0 [mm], log n
SW_BOUNDS = ((-7.0, 5.0), (np.log(0.01), np.log(30.0)), (-5.0, np.log(19.0)))  # u, s, v


def rr_cdf(x, theta):
    """Rosin-Rammler CDF. theta = (log x0 [mm], log n). x in mm -> fraction passing."""
    x0, n = np.exp(theta[0]), np.exp(theta[1])
    return 1.0 - np.exp(-(np.asarray(x, float) / x0) ** n)


def _sw_params(theta, gmax):
    xmax = gmax * (1.0 + np.exp(theta[0]))
    return xmax, np.exp(theta[1]), 1.0 + np.exp(theta[2])          # xmax, L = ln(xmax/x50), b


def swebrec_cdf(x, theta, gmax):
    """Swebrec CDF. theta = (u, s, v) as above, gmax = largest fitted grain [mm]. x in mm -> fraction."""
    xmax, L, b = _sw_params(theta, gmax)
    x = np.asarray(x, float)
    t = np.log(xmax / np.minimum(x, xmax)) / L
    return np.where(x < xmax, 1.0 / (1.0 + t ** b), 1.0)


def _rr_nll(theta, x, w, dc):
    if any(not lo <= t <= hi for t, (lo, hi) in zip(theta, RR_BOUNDS)):
        return np.inf
    lx0, ln_ = theta
    n = np.exp(ln_)
    z = np.log(x) - lx0
    logf = ln_ - lx0 + (n - 1.0) * z - np.exp(n * z)
    log_surv_dc = -np.exp(n * (np.log(dc) - lx0))                  # log(1 - F(dc)), closed form
    return -float(np.sum(w * (logf - log_surv_dc)))


def _sw_nll(theta, x, w, dc, gmax):
    if any(not lo <= t <= hi for t, (lo, hi) in zip(theta, SW_BOUNDS)):
        return np.inf
    xmax, L, b = _sw_params(theta, gmax)
    t = np.log(xmax / x) / L                                       # > 0 since x <= gmax < xmax
    logf = np.log(b) + (b - 1.0) * np.log(t) - np.log(x) - np.log(L) - 2.0 * np.log1p(t ** b)
    tc = np.log(xmax / dc) / L
    log_surv_dc = b * np.log(tc) - np.log1p(tc ** b)               # log(1 - F(dc)), closed form
    return -float(np.sum(w * (logf - log_surv_dc)))


def fit_tail(b_mm, mass, dc, form):
    """Truncated mass-weighted MLE of form 'rr' or 'swebrec' to grains b_mm >= dc (Nelder-Mead, several starts).
    In: b_mm, mass (n,), dc [mm]. Out: (cdf: callable x_mm -> fraction, theta, converged: bool)."""
    from scipy.optimize import minimize
    x, m = np.asarray(b_mm, float), np.asarray(mass, float)
    w = m / m.sum()
    gmax = float(x.max())
    if form == "rr":
        med = float(np.exp(np.sum(w * np.log(x))))
        starts = [(np.log(x0), np.log(n)) for x0 in (med, dc) for n in (0.5, 1.0, 2.0)]
        nll = lambda th: _rr_nll(th, x, w, dc)
    elif form == "swebrec":
        starts = [(u, np.log(L), np.log(b - 1.0)) for u in (-2.0, 0.0, 1.0) for L in (1.0, 5.0) for b in (1.5, 3.0)]
        nll = lambda th: _sw_nll(th, x, w, dc, gmax)
    else:
        raise ValueError(f"unknown form: {form}")
    best = None
    for th0 in starts:
        r = minimize(nll, np.asarray(th0, float), method="Nelder-Mead",
                     options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        return None, None, False
    th = best.x
    cdf = (lambda xx: rr_cdf(xx, th)) if form == "rr" else (lambda xx: swebrec_cdf(xx, th, gmax))
    return cdf, th, bool(best.success)


def tail_at_bound(theta, form, tol=1e-3):
    """True if a fitted tail parameter sits on its box bound (then the MLE is set by the box, not the data)."""
    bounds = RR_BOUNDS if form == "rr" else SW_BOUNDS
    return any(min(t - lo, hi - t) < tol for t, (lo, hi) in zip(theta, bounds))


def parametric_tail(coarse, dc, form, fallback_curve):
    """Curve from the measured coarse grains alone, extrapolated into the fines.

    In: coarse (CoarseResult, pooled over the soil's photos), dc [mm], form 'rr' | 'swebrec',
        fallback_curve (11,) percent: the training fold's mean curve, the only fitted part.
    Out: ((11,) valid curve in percent, status) with status 'fit', 'no_grains' (none >= dc),
         'too_few' (fewer than TAIL_MIN_GRAINS) or 'failed' (no finite / converged fit): these three
         return the fallback curve. 'fit_at_bound': a fit with a parameter on its box bound (kept, counted).
    """
    from soilgsd.metrics import clean_curve
    c = coarse.above(dc)
    if c.b_mm.size == 0:
        return clean_curve(fallback_curve), "no_grains"
    if c.b_mm.size < TAIL_MIN_GRAINS:
        return clean_curve(fallback_curve), "too_few"
    cdf, th, ok = fit_tail(c.b_mm, c.mass, dc, form)
    if cdf is None or not ok:
        return clean_curve(fallback_curve), "failed"
    P = 100.0 * cdf(SIEVES)
    P[-1] = 100.0
    return clean_curve(P), ("fit_at_bound" if tail_at_bound(th, form) else "fit")


# Layout of the 67-value Path B feature vector (pipeline.extract): thumbnail 48, texture 10,
# colour 6, coarse stats 3. The image features do not depend on the segmenter.
TEXTURE_COLS = slice(48, 58)


# Regression on texture statistics only: PathB (clr-PCA head + StandardScaler + Ridge) on the
# 10 texture values. Fit on the training fold only.
# In: X_train (n, 67) full feature vectors, C_train (n, 11) percent; r, alpha as in PathB.
# Out: predict(x) taking one full (67,) feature vector, returning an (11,) valid curve in percent.
def texture_only(X_train, C_train, r=3, alpha=10.0):
    from soilgsd.path_b import PathB
    X_tex = np.atleast_2d(np.asarray(X_train, float))[:, TEXTURE_COLS]
    model = PathB(r, alpha).fit(X_tex, np.asarray(C_train, float))

    def predict(x):
        return model.predict(np.asarray(x, float)[TEXTURE_COLS])
    return predict
