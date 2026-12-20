"""Baselines and ablations promised in the proposal (PROJECT.md 5), run by leave-one-soil-out on the SAM cache.

Items (pick with --only, comma-separated; run one item per call so each gets its own run folder):
  texture    texture-only baseline: PathB (r 3, alpha 10) on the 10 texture features only
  weighting  ablation: mass a*b^2 / a*b^3 / area / count weights inside G_coarse (Eq. 3)
  dvalues    D10 / D50 / D60 errors of mean_curve, pure_b and adaptive
  weibull    GRAI-style regression to two Weibull parameters, plus the fit-only floor
  tail       Rosin-Rammler / Swebrec fitted to the coarse grains and extrapolated into the fines

References computed in every run (same folds, same soil order, so paired bootstraps need no other file):
  mean_curve  fold mean curve                                           (LOSO 89.89)
  pure_b      PathB on all 67 features incl. the SAM coarse stats      (LOSO 42.97)
  adaptive    pure_b + Eq. 5 stitch, kappa 3, d_c 6.3                   (LOSO 42.59)

Split rule (fixed Nov 30, before any of these results): gravelly = true P(6.3) < 95, i.e. more than
5 % of the mass at 6.3 mm and up; the others are fine. Everything fitted to data is fitted on the
training fold only (soilgsd.cv.leave_one_soil_out). Paired bootstrap: 10000 resamples of soils, seed 0.

Usage:  uv run python scripts/promised_baselines.py --only texture [--limit N]
Writes: runs/<stamp>_promised_baselines/{per_soil.csv, summary.txt, results_rows.csv}
"""
import csv
import datetime
import io
import subprocess
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from soilgsd import baselines, config, data
from soilgsd.config import ID_COLUMN, SIEVE_COLUMNS, Config
from soilgsd.cv import leave_one_soil_out
from soilgsd.metrics import clean_curve, d_value, emd
from soilgsd.path_a import CoarseResult
from soilgsd.path_b import comp_to_clr, curve_to_comp
from soilgsd.path_c import blend
from soilgsd.pipeline import add_tool_args, make_tools

from ceiling_analysis import GRAVELLY_MAX_P63, emd_parts
from coarse_share_nested import DC_MM, I_C, PathBScaled, load_extracted, paired_bootstrap

ITEMS = ("texture", "weighting", "dvalues", "weibull", "tail")


class Context:
    """Everything one run shares: soils, labels, config, and the reference predictors."""

    def __init__(self, xs, C, cfg, seg_name):
        self.xs, self.C, self.cfg, self.seg_name = xs, C, cfg, seg_name
        self.ids = [x.sample_id for x in xs]
        self.by_id = {x.sample_id: x for x in xs}
        self.labels = pd.DataFrame(C, columns=SIEVE_COLUMNS)
        self.labels.insert(0, ID_COLUMN, self.ids)
        self.gravelly = C[:, I_C] < GRAVELLY_MAX_P63
        self.refs = {}                                      # method -> LOSO result table (indexed by id)

    def X(self, train):
        """Full (n, 67) feature matrix of the training-fold soils."""
        return np.stack([self.by_id[s].feats for s in train[ID_COLUMN]])

    def fold_b(self, train):
        return PathBScaled(self.cfg.n_pca, self.cfg.ridge_alpha, 1.0).fit(self.X(train), train[SIEVE_COLUMNS].to_numpy(float))

    def loso(self, fit_predict):
        """LOSO of one fit_predict. -> DataFrame indexed by sample_id: emd + the 11 predicted columns."""
        return leave_one_soil_out(self.labels, fit_predict).set_index(ID_COLUMN).loc[self.ids]

    def reference(self, name):
        """LOSO of a reference method, computed once per run."""
        if name not in self.refs:
            fp = {
                "mean_curve": lambda train, held: baselines.mean_curve(train[SIEVE_COLUMNS].to_numpy(float)),
                "pure_b": lambda train, held: self.fold_b(train).predict(self.by_id[held].feats),
                "adaptive": lambda train, held: blend(self.fold_b(train).predict(self.by_id[held].feats),
                                                      self.by_id[held].coarse, DC_MM, self.cfg),
            }[name]
            self.refs[name] = self.loso(fp)
        return self.refs[name]

    def split_line(self, name, e):
        """'name  all / gravelly / fine' for a per-soil EMD array."""
        g = self.gravelly
        return f"{name:22s} {e.mean():6.2f}   gravelly ({g.sum()}) {e[g].mean():6.2f}   fine ({(~g).sum()}) {e[~g].mean():6.2f}"

    def boot_line(self, name, e, ref_name):
        d, lo, hi = paired_bootstrap(e, self.reference(ref_name)["emd"].to_numpy())
        return f"{name} - {ref_name}: {d:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]", (d, lo, hi)


# ---------------------------------------------------------------- items
def item_texture(ctx):
    """Texture-only baseline. -> (per-soil columns, summary lines, results rows [(key, cv, note)])"""
    res = ctx.loso(lambda train, held: baselines.texture_only(
        ctx.X(train), train[SIEVE_COLUMNS].to_numpy(float), ctx.cfg.n_pca, ctx.cfg.ridge_alpha)(ctx.by_id[held].feats))
    e = res["emd"].to_numpy()
    pb = ctx.reference("pure_b")["emd"].to_numpy()
    bl, (d, lo, hi) = ctx.boot_line("texture_only", e, "pure_b")
    lines = [ctx.split_line("texture_only", e), ctx.split_line("pure_b (SAM, ref)", pb), bl,
             "Nov 12 scratch number (classical features, PROJECT.md 11.2): 41.4"]
    g = ctx.gravelly
    note = (f"LOSO 24 soils; PathB r={ctx.cfg.n_pca} alpha={ctx.cfg.ridge_alpha} on feats[48:58] (10 texture values) only; "
            f"gravelly ({g.sum()}) {e[g].mean():.2f}, fine ({(~g).sum()}) {e[~g].mean():.2f}; "
            f"minus SAM pure_b ({pb.mean():.2f}): {d:+.2f}, 95% paired bootstrap [{lo:+.2f}, {hi:+.2f}]; "
            f"Nov 12 scratch value 41.4 (PROJECT.md 11.2)")
    return {"texture_only": e, "pure_b": pb}, lines, [("texture_only", e.mean(), note)]


WEIGHTS = {  # G_coarse grain weight from the stored CoarseResult (mass = a * b^2, path_a.measure)
    "mass": lambda c: c.mass,                     # a b^2, the method (reference)
    "ab3": lambda c: c.mass * c.b_mm,             # a b^3
    "area": lambda c: c.area_mm2,                 # mask area in mm^2
    "count": lambda c: np.ones_like(c.b_mm),      # every grain counts once
}


def reweighted(coarse, name):
    """The grains of `coarse` with the G weight replaced. CoarseResult -> CoarseResult (b, area, tray kept)."""
    return CoarseResult(coarse.b_mm, np.asarray(WEIGHTS[name](coarse), float), coarse.area_mm2, coarse.tray_mm2)


def stitch_variant(pB, coarse, name, cfg, fixed_neff):
    """Eq. 5 with the G weights of variant `name`, through path_c.blend unchanged.

    fixed_neff=True keeps w at the mass-based value n_eff(mass) / (n_eff(mass) + kappa): blend recomputes
    n_eff from the weights it is given, so kappa is rescaled per soil to kappa * n_eff(variant) / n_eff(mass),
    which gives exactly the same w. fixed_neff=False lets n_eff follow the weights (the coupled version).
    pB: (11,) Path B curve, coarse: CoarseResult of the soil. -> ((11,) curve, w used)
    """
    c = coarse.above(DC_MM)
    if c.mass.size == 0:                               # no grains at d_c and up: blend returns Path B
        return blend(pB, coarse, DC_MM, cfg), 0.0
    cv_ = reweighted(c, name)
    k = cfg.kappa * cv_.n_eff / c.n_eff if fixed_neff else cfg.kappa
    w = cv_.n_eff / (cv_.n_eff + k)
    return blend(pB, cv_, DC_MM, replace(cfg, kappa=k)), w


def item_weighting(ctx):
    """Ablation: weight of a grain in G_coarse (Eq. 3). n_eff held at the mass value; coupled rows separate."""
    pb = ctx.reference("pure_b")
    ad = ctx.reference("adaptive")["emd"].to_numpy()
    cols, lines, rows, g = {}, [], [], ctx.gravelly
    for fixed in (True, False):
        tag = "" if fixed else "_coupled"
        for name in WEIGHTS:
            if name == "mass" and not fixed:
                continue                               # identical to the fixed mass row
            e, ws, above = [], [], []
            for i, sid in enumerate(ctx.ids):
                P, w = stitch_variant(pb.loc[sid, SIEVE_COLUMNS].to_numpy(float), ctx.by_id[sid].coarse,
                                      name, ctx.cfg, fixed)
                e.append(emd(ctx.C[i], P))
                above.append(emd_parts(ctx.C[i], P)[1])
                ws.append(w)
            e, above, ws = np.array(e), np.array(above), np.array(ws)
            key = f"G_{name}{tag}"
            cols[key] = e
            if name == "mass":
                if not np.allclose(e, ad, atol=1e-9):
                    raise AssertionError("mass variant does not reproduce adaptive soil by soil")
                lines.append(ctx.split_line(key, e) + f"   from 6.3 up {above.mean():.2f}   (= adaptive, checked per soil)")
                rows.append((key, e.mean(), f"LOSO 24 soils; G_coarse weight a*b^2 (the method); gravelly ({g.sum()}) "
                             f"{e[g].mean():.2f}, fine ({(~g).sum()}) {e[~g].mean():.2f}; EMD from 6.3 mm up {above.mean():.2f}; "
                             f"equals 20261127_020959_loso_sam/adaptive soil by soil"))
                continue
            bl, (d, lo, hi) = ctx.boot_line(key, e, "adaptive")
            wdesc = ("w held at the mass-based value (kappa rescaled per soil)" if fixed
                     else f"n_eff from the variant weights, w {ws[ws > 0].min():.3f} to {ws.max():.3f}")
            lines += [ctx.split_line(key, e) + f"   from 6.3 up {above.mean():.2f}", "  " + bl.replace("adaptive", "G_mass")]
            rows.append((key, e.mean(), f"LOSO 24 soils; G_coarse weight {name} (a*b^2 replaced), {wdesc}; "
                         f"gravelly ({g.sum()}) {e[g].mean():.2f}, fine ({(~g).sum()}) {e[~g].mean():.2f}; "
                         f"EMD from 6.3 mm up {above.mean():.2f}; minus mass a*b^2 ({ad.mean():.2f}): {d:+.2f}, "
                         f"95% paired bootstrap [{lo:+.2f}, {hi:+.2f}]" + ("; coupled version, not the ablation" if not fixed else "")))
        if fixed:
            lines.append("-- coupled (n_eff also from the variant weights; changes w as well, so not the G ablation):")
    pbe = pb["emd"].to_numpy()
    lines.append(ctx.split_line("pure_b (no stitch)", pbe) + f"   from 6.3 up "
                 f"{np.mean([emd_parts(ctx.C[i], pb.loc[s, SIEVE_COLUMNS].to_numpy(float))[1] for i, s in enumerate(ctx.ids)]):.2f}")
    return cols, lines, rows


D_QS = (10, 50, 60)
D_METHODS = ("mean_curve", "pure_b", "adaptive")


def item_dvalues(ctx):
    """D10 / D50 / D60 errors of the LOSO curves of mean_curve, pure_b and adaptive.

    Rules (fixed Dec 20, before the first run):
      - D_q from metrics.d_value: linear in log10(size) between the bracketing sieves of the monotone
        curve; below P(0.002 mm) it is censored and clipped to 0.002 mm.
      - Error = |log10 D_pred - log10 D_true|, in orders of magnitude (decades).
      - A soil where both D_pred and D_true are censored is excluded from the mean and median (its error
        would be 0 by construction); the count of such soils and the censoring agreement rate
        (share of soils where pred and true are both censored or both not) are reported separately.
      - A soil where exactly one side is censored stays in; its error is a lower bound.
      - Split: gravelly = true P(6.3) < 95 (as everywhere in this script). Medians are the headline:
        a few curves far off in the fines dominate the mean.
    Writes dvalues.csv (one row per soil x method x q) into the run folder.
    """
    rows_long = []
    for m in D_METHODS:
        res = ctx.reference(m)
        for i, sid in enumerate(ctx.ids):
            pred = res.loc[sid, SIEVE_COLUMNS].to_numpy(float)
            for q in D_QS:
                dt, ct = d_value(ctx.C[i], q)
                dp, cp = d_value(pred, q)
                rows_long.append({ID_COLUMN: sid, "method": m, "q": q, "gravelly": bool(ctx.gravelly[i]),
                                  "D_true_mm": dt, "D_pred_mm": dp, "cens_true": ct, "cens_pred": cp,
                                  "err_dec": abs(np.log10(dp) - np.log10(dt))})
    L = pd.DataFrame(rows_long)
    L.to_csv(ctx.run_dir / "dvalues.csv", index=False)
    lines = ["D_q error |log10 D_pred - log10 D_true| in decades; median / mean over soils not censored on both sides",
             f"{'method':11s} {'q':>3s} {'n':>3s} {'median':>7s} {'mean':>6s} {'grav med':>8s} {'fine med':>8s} "
             f"{'both cens':>9s} {'one cens':>8s} {'agree':>6s} {'true cens':>9s}"]
    stats = []
    for m in D_METHODS:
        for q in D_QS:
            s = L[(L.method == m) & (L.q == q)]
            both = s.cens_true & s.cens_pred
            k = s[~both]
            one = int((s.cens_true ^ s.cens_pred).sum())
            agree = float((s.cens_true == s.cens_pred).mean())
            st = dict(method=m, q=q, n=len(k), median=k.err_dec.median(), mean=k.err_dec.mean(),
                      grav_median=k[k.gravelly].err_dec.median(), fine_median=k[~k.gravelly].err_dec.median(),
                      grav_n=int(k.gravelly.sum()), fine_n=int((~k.gravelly).sum()),
                      both_cens=int(both.sum()), one_cens=one, agree=agree, true_cens=int(s.cens_true.sum()))
            stats.append(st)
            lines.append(f"{m:11s} D{q:<2d} {st['n']:3d} {st['median']:7.3f} {st['mean']:6.3f} {st['grav_median']:8.3f} "
                         f"{st['fine_median']:8.3f} {st['both_cens']:9d} {st['one_cens']:8d} {agree:6.2f} {st['true_cens']:9d}")
    S = pd.DataFrame(stats)
    S.to_csv(ctx.run_dir / "dvalues_summary.csv", index=False)
    rows = []
    for m in D_METHODS:
        s = S[S.method == m].set_index("q")
        e = ctx.reference(m)["emd"].to_numpy()
        note = "; ".join(f"D{q} median {s.loc[q, 'median']:.3f} / mean {s.loc[q, 'mean']:.3f} decades "
                         f"(n {s.loc[q, 'n']}, both censored {s.loc[q, 'both_cens']}, one censored {s.loc[q, 'one_cens']})"
                         for q in D_QS)
        rows.append((f"dvalues_{m}", e.mean(), f"LOSO 24 soils; cv_emd is the method's EMD; D-value errors "
                     f"|log10 D_pred - log10 D_true|: {note}; censored below 0.002 mm; per soil in dvalues.csv"))
    return {}, lines, rows


def pca_floor(ctx):
    """Best curve the r-dim clr-PCA basis can express for each held-out soil: basis fitted on the other
    soils (as in LOSO), held-out clr projected onto it and mapped back. Uses the held-out label: a bound.
    -> (n,) EMD"""
    out = []
    for i in range(len(ctx.ids)):
        tr = np.arange(len(ctx.ids)) != i
        clr = np.stack([comp_to_clr(curve_to_comp(c)) for c in ctx.C[tr]])
        pca = PCA(n_components=min(ctx.cfg.n_pca, tr.sum() - 1)).fit(clr)
        z = pca.transform(comp_to_clr(curve_to_comp(ctx.C[i]))[None])[0]
        e = np.exp(pca.mean_ + z @ pca.components_ - (pca.mean_ + z @ pca.components_).max())
        out.append(emd(ctx.C[i], clean_curve(100.0 * np.cumsum(e / e.sum()))))
    return np.array(out)


def item_weibull(ctx):
    """GRAI-style Weibull regression on all 67 features (incl. the SAM coarse stats), plus two floors:
    each true curve against its own best Weibull fit (2-parameter family) and against its LOSO r = 3
    clr-PCA projection (pure_b's basis). The floors use the held-out label: bounds, not methods."""
    n_failed = []

    def fp(train, held):
        pr = baselines.weibull_regression(ctx.X(train), train[SIEVE_COLUMNS].to_numpy(float), ctx.cfg.ridge_alpha)
        n_failed.append(pr.n_failed)
        return pr(ctx.by_id[held].feats)
    e = ctx.loso(fp)["emd"].to_numpy()
    fits = [baselines.fit_weibull(c) for c in ctx.C]
    floor = np.array([emd(c, clean_curve(baselines.weibull_curve(th))) for c, (th, _) in zip(ctx.C, fits)])
    n_fit_fail = sum(not ok for _, ok in fits)
    pfloor = pca_floor(ctx)
    pb = ctx.reference("pure_b")["emd"].to_numpy()
    bl, (d, lo, hi) = ctx.boot_line("weibull_regression", e, "pure_b")
    g = ctx.gravelly
    lines = [ctx.split_line("weibull_regression", e), ctx.split_line("pure_b (SAM, ref)", pb), bl,
             ctx.split_line("weibull_fit_floor", floor) + f"   ({n_fit_fail} of {len(fits)} fits not converged)",
             ctx.split_line("pca_r3_floor", pfloor),
             f"training-fold Weibull fits not converged, summed over folds: {sum(n_failed)}",
             "fitted parameters (all soils): log10 lam " + ", ".join(f"{th[0]:.2f}" for th, _ in fits),
             "                               k " + ", ".join(f"{np.exp(th[1]):.2f}" for th, _ in fits)]
    split = lambda a: f"gravelly ({g.sum()}) {a[g].mean():.2f}, fine ({(~g).sum()}) {a[~g].mean():.2f}"
    rows = [("weibull_regression", e.mean(),
             f"LOSO 24 soils; least-squares Weibull (log10 lam, log k) per training curve, StandardScaler + Ridge "
             f"alpha={ctx.cfg.ridge_alpha} from all 67 features (SAM coarse stats); {split(e)}; minus SAM pure_b "
             f"({pb.mean():.2f}): {d:+.2f}, 95% paired bootstrap [{lo:+.2f}, {hi:+.2f}]; "
             f"training fits not converged: {sum(n_failed)}"),
            ("weibull_fit_floor", floor.mean(),
             f"each true curve against its own best Weibull fit; {split(floor)}; {n_fit_fail} fits not converged; "
             f"uses the held-out label (bound, not a method)"),
            ("pca_r3_floor", pfloor.mean(),
             f"each true curve against its projection on the r={ctx.cfg.n_pca} clr-PCA basis fitted on the other 23 soils; "
             f"{split(pfloor)}; uses the held-out label (bound, not a method)")]
    return {"weibull_regression": e, "weibull_fit_floor": floor, "pca_r3_floor": pfloor, "pure_b": pb}, lines, rows


def item_tail(ctx):
    """Rosin-Rammler and Swebrec fitted to the SAM grains of d_c and up (truncated, mass-weighted MLE) and
    extrapolated over the whole curve. No learned part; soils without a fit use the fold's mean curve."""
    cols, lines, rows, g = {}, [], [], ctx.gravelly
    mc = ctx.reference("mean_curve")["emd"].to_numpy()
    for form, key in (("rr", "tail_rosin_rammler"), ("swebrec", "tail_swebrec")):
        status = {}

        def fp(train, held):
            P, st = baselines.parametric_tail(ctx.by_id[held].coarse, DC_MM, form,
                                              baselines.mean_curve(train[SIEVE_COLUMNS].to_numpy(float)))
            status[held] = st
            return P
        res = ctx.loso(fp)
        e = res["emd"].to_numpy()
        st = pd.Series(status).loc[ctx.ids]
        fit = st.isin(["fit", "fit_at_bound"]).to_numpy()
        counts = st.value_counts().to_dict()
        cols[key] = e
        cols[key + "_status"] = st.to_numpy()
        P = res[SIEVE_COLUMNS].to_numpy(float)
        miss63 = np.abs(P[fit, I_C] - ctx.C[fit, I_C]).mean()
        bl, (d, lo, hi) = ctx.boot_line(key, e, "mean_curve")
        lines += [ctx.split_line(key, e), f"  status: {counts}",
                  f"  fitted soils only ({fit.sum()}): {e[fit].mean():.2f} (mean curve on them {mc[fit].mean():.2f}); "
                  f"mean |P(6.3) pred - true| {miss63:.1f} points",
                  "  " + bl]
        rows.append((key, e.mean(),
                     f"LOSO 24 soils; {form} CDF fitted to SAM grains >= {DC_MM} mm by truncated mass-weighted MLE, "
                     f"P = 100 F at every sieve, no learned part; fallback to the fold mean curve: {counts}; "
                     f"gravelly ({g.sum()}) {e[g].mean():.2f}, fine ({(~g).sum()}) {e[~g].mean():.2f}; fitted soils "
                     f"({fit.sum()}) {e[fit].mean():.2f} vs mean curve {mc[fit].mean():.2f} on them; minus mean_curve "
                     f"({mc.mean():.2f}): {d:+.2f}, 95% paired bootstrap [{lo:+.2f}, {hi:+.2f}]"))
    cols["mean_curve"] = mc
    lines.append(ctx.split_line("mean_curve (ref)", mc))
    return cols, lines, rows


ITEM_FUNCS = {"texture": item_texture, "weighting": item_weighting, "dvalues": item_dvalues, "weibull": item_weibull,
              "tail": item_tail}


# ---------------------------------------------------------------- main
def git_commit():
    """Short HEAD, with +dirty when tracked files differ (the rows are then re-stamped after the commit)."""
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    return head + ("+dirty" if dirty else "")


def rows_csv(rows, run_name, conf, commit):
    """results.csv lines (LF endings, same columns) for [(key, cv, note)]."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    for key, cv, note in rows:
        w.writerow([f"{run_name}/{key}", datetime.date.today().isoformat(), conf, commit, round(float(cv), 2), "", note])
    return buf.getvalue()


def main():
    p = add_tool_args(config.base_parser(__doc__))
    p.set_defaults(segmenter="sam")
    p.add_argument("--only", required=True, help="comma-separated subset of: " + ",".join(ITEMS))
    a = p.parse_args()
    items = [s.strip() for s in a.only.split(",") if s.strip()]
    bad = [s for s in items if s not in ITEM_FUNCS]
    if bad:
        raise SystemExit(f"unknown or unbuilt items: {bad}")
    ycfg = config.load_config(a.config)
    config.set_seed(ycfg["seed"])
    cfg = replace(Config.from_yaml(ycfg), blend_mode="adaptive")
    seg, emb = make_tools(ycfg, a)
    D = data.load_kaggle(config.kaggle_dir(ycfg))
    xs = load_extracted(D, seg, cfg, emb, ycfg, a.limit)["train"]
    C = np.asarray(D["curves"], float)[: len(xs)]
    ctx = Context(xs, C, cfg, seg.name)
    run_dir = config.new_run_dir(ycfg, "promised_baselines")
    ctx.run_dir = run_dir

    per = pd.DataFrame({"true_P6.3": C[:, I_C], "gravelly": ctx.gravelly}, index=pd.Index(ctx.ids, name=ID_COLUMN))
    lines = [f"soils {len(xs)} | segmenter {seg.name} | kappa {cfg.kappa} | d_c {DC_MM} | items {','.join(items)}"]
    rows = []
    for it in items:
        cols, ls, rs = ITEM_FUNCS[it](ctx)
        for k, v in cols.items():
            per[k] = v
        lines += ["", f"[{it}]"] + ls
        rows += rs
    per.to_csv(run_dir / "per_soil.csv")
    text = "\n".join(lines)
    print(text)
    (run_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    conf = (f"segmenter={seg.name} kappa={cfg.kappa} d_c={DC_MM} n_pca={cfg.n_pca} ridge_alpha={cfg.ridge_alpha} "
            f"crop={cfg.tray_crop_frac} max_side={cfg.max_side} script=scripts/promised_baselines.py --only {','.join(items)}")
    (run_dir / "results_rows.csv").write_text(rows_csv(rows, run_dir.name, conf, git_commit()), encoding="utf-8", newline="")
    print(f"\nwritten to {run_dir}")


if __name__ == "__main__":
    main()
