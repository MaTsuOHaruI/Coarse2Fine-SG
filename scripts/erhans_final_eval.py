"""Lane D final-report evaluation, from trusted team extraction caches.

Run from repository root after committing this script. No photos, GPU, SAM model,
or test labels are needed; only training labels and the existing extracted cache.
"""
import argparse
import csv
import datetime as dt
import hashlib
import itertools
import pickle
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from soilgsd import config, data
from soilgsd.baselines import mean_curve
from soilgsd.config import Config, ID_COLUMN, SIEVES, SIEVE_COLUMNS
from soilgsd.metrics import clean_curve, emd
from soilgsd.path_b import PathB
from soilgsd.path_c import blend

DC = 6.3
IC = SIEVE_COLUMNS.index('6.3')
# Declared before running: small grid, same rank and kappa candidates as project.
RANKS = (2, 3)
ALPHAS = (1., 3., 10., 30., 100.)
KAPPAS = (1., 3., 10., 30., 100.)
FIELDS = ['run_name', 'date', 'config', 'commit', 'cv_emd', 'leaderboard_score', 'notes']


def paired_bootstrap(a, b, n=10000, seed=0):
    """Mean EMD difference a-b, percentile interval, shared soil indices."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 1 or a.shape != b.shape or not len(a) or not np.isfinite([a,b]).all():
        raise ValueError('paired finite vectors with matching soil order required')
    d = a-b
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def sam_only(curves, coarse, cfg):
    """Fold mean at <=6.3; hard conditional SAM shape above; mean if no grains.

    Preserve P(6.3) from the training mean even if a grain equals the boundary.
    Path A measures a conditional coarse CDF, not the total gravel mass.
    """
    p = clean_curve(mean_curve(curves))
    if not coarse.above(DC).mass.size:
        return p
    g = coarse.G(DC)
    if not np.isfinite(g[IC:]).all():
        raise ValueError('nonfinite SAM coarse curve')
    p[IC+1:] = p[IC] + (100. - p[IC]) * g[IC+1:]
    return clean_curve(p)


def fold_predictions(xs, curves, train, held, r, alpha, cfg, kappas):
    model = PathB(r, alpha).fit(np.stack([xs[i].feats for i in train]), curves[train])
    pb = model.predict(xs[held].feats)
    return pb, {k: blend(pb, xs[held].coarse, DC, replace(cfg, kappa=k, blend_mode='adaptive'))
                for k in kappas}


def evaluate(xs, curves, cfg, hybrid=True):
    """Independent nested selection for pure_b and hybrid; retain outer curves.

    The fixed configurations reproduce the published plain LOSO comparators.
    All feature scaling, composition PCA and regression are inside each fit.
    """
    curves = np.asarray(curves, float)
    n = len(xs)
    if n < 4 or curves.shape != (n, len(SIEVES)):
        raise ValueError('need >=4 matched soils with eleven sieve labels')
    if len({x.sample_id for x in xs}) != n:
        raise ValueError('duplicate soil IDs')
    if not np.isfinite(curves).all() or not np.isfinite(np.stack([x.feats for x in xs])).all():
        raise ValueError('nonfinite labels/features')
    pb_grid = list(itertools.product(RANKS, ALPHAS))
    hy_grid = list(itertools.product(RANKS, ALPHAS, KAPPAS)) if hybrid else []
    names = ['fixed_pure_b','nested_pure_b']
    if hybrid:
        names += ['mean_curve','sam_only','fixed_hybrid','nested_hybrid']
    pred = {k: [] for k in names}
    picks = []
    # No across-fold fitted objects or labels are shared in this implementation.
    all_idx = np.arange(n)
    for outer in all_idx:
        tr = all_idx[all_idx != outer]
        pb_errors = {g: [] for g in pb_grid}
        hy_errors = {g: [] for g in hy_grid}
        for inner in tr:
            it = tr[tr != inner]
            for r, a in pb_grid:
                pb, hs = fold_predictions(xs, curves, it, inner, r, a, cfg, KAPPAS if hybrid else ())
                pb_errors[r,a].append(emd(curves[inner], pb))
                for k, ph in hs.items():
                    hy_errors[r,a,k].append(emd(curves[inner], ph))
        # Stable ties prefer first grid point; no access to outer label here.
        bp = min(pb_grid, key=lambda g: np.mean(pb_errors[g]))
        fixed_pb, fixed_h = fold_predictions(xs, curves, tr, outer, cfg.n_pca, cfg.ridge_alpha, cfg, (cfg.kappa,) if hybrid else ())
        pb, _ = fold_predictions(xs, curves, tr, outer, *bp, cfg, ())
        pred['fixed_pure_b'].append(fixed_pb)
        pred['nested_pure_b'].append(pb)
        row = {ID_COLUMN: xs[outer].sample_id, 'pure_b_r': bp[0], 'pure_b_alpha': bp[1],
               'pure_b_inner_emd': float(np.mean(pb_errors[bp]))}
        if hybrid:
            hp = min(hy_grid, key=lambda g: np.mean(hy_errors[g]))
            _, hs = fold_predictions(xs, curves, tr, outer, hp[0], hp[1], cfg, (hp[2],))
            pred['mean_curve'].append(clean_curve(mean_curve(curves[tr])))
            pred['sam_only'].append(sam_only(curves[tr], xs[outer].coarse, cfg))
            pred['fixed_hybrid'].append(fixed_h[cfg.kappa])
            pred['nested_hybrid'].append(hs[hp[2]])
            row.update(hybrid_r=hp[0], hybrid_alpha=hp[1], hybrid_kappa=hp[2],
                       hybrid_inner_emd=float(np.mean(hy_errors[hp])))
        picks.append(row)
    return {k: np.stack(v) for k,v in pred.items()}, pd.DataFrame(picks)


def load_cache(path, labels):
    """Only unpickle a trusted team's cache; align by sample ID, never row position."""
    with Path(path).open('rb') as f:
        xs = pickle.load(f)['train']
    by_id = {str(x.sample_id): x for x in xs}
    if len(xs) != len(by_id) or labels[ID_COLUMN].duplicated().any():
        raise ValueError('duplicate cache or label IDs')
    ids = labels[ID_COLUMN].astype(str).tolist()
    if set(ids) != set(by_id):
        raise ValueError(f'cache/labels mismatch: missing={set(ids)-set(by_id)}, extra={set(by_id)-set(ids)}')
    return [by_id[i] for i in ids]


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()


def provenance():
    root = config.REPO_ROOT
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=root, text=True).strip()
    head = git('rev-parse','HEAD')
    dirty = bool(git('status','--porcelain','--untracked-files=no'))
    rel = str(Path(__file__).resolve().relative_to(root)).replace('\\','/')
    tracked = bool(git('ls-files','--',rel))
    if dirty or not tracked:
        return head + '+dirty-or-untracked', False
    return head, True


def output_report(run, xs, C, pred, picks, conf, commit, seed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids = [str(x.sample_id) for x in xs]
    gravel = C[:, IC] < 95.
    masks = {'all': np.ones(len(C), bool), 'gravelly': gravel, 'fine': ~gravel}
    errors = {m: np.array([emd(t,p) for t,p in zip(C,P)]) for m,P in pred.items()}
    per = pd.DataFrame({ID_COLUMN: ids,'true_P6.3': C[:, IC],'gravelly': gravel, **errors})
    per.to_csv(run/'per_soil.csv',index=False)
    picks.to_csv(run/'outer_picks.csv',index=False)
    long = []
    for m,P in pred.items():
        for i,s in enumerate(ids):
            for j,d in enumerate(SIEVES):
                long.append((s,m,d,C[i,j],P[i,j],abs(C[i,j]-P[i,j])))
    pd.DataFrame(long,columns=[ID_COLUMN,'method','sieve_mm','true_pct','pred_pct','abs_error_pp']).to_csv(run/'curves.csv',index=False)
    rows=[]; summary=[]; sieve=[]; comparisons=[]; examples=[]
    def row(key, value, note):
        rows.append([f'{run.name}/{key}',dt.date.today().isoformat(),conf,commit,value,'',note])
    for m,e in errors.items():
        scores = {g:float(e[mask].mean()) for g,mask in masks.items()}
        _, lo, hi = paired_bootstrap(e, np.zeros_like(e), seed=seed)
        summary.append({'method':m,**scores,'mean_ci_low':lo,'mean_ci_high':hi})
        row(m, f"{scores['all']:.2f}", f"{'nested outer LOSO' if 'nested' in m else 'fixed LOSO'} {len(C)} soils; gravelly ({gravel.sum()}) {scores['gravelly']:.6f}, fine ({(~gravel).sum()}) {scores['fine']:.6f}; mean EMD 95% soil bootstrap [{lo:.6f}, {hi:.6f}], 10000 draws, seed={seed}; full precision in summary.csv")
        for g,mask in masks.items():
            mae = np.abs(C[mask]-pred[m][mask]).mean(0)
            for d,val in zip(SIEVES,mae):
                sieve.append((m,g,int(mask.sum()),d,float(val)))
            row(f'{m}/per_sieve_{g}', '', 'per-sieve MAE (percentage points), n='+str(mask.sum())+'; '+ '; '.join(f'{d:g}mm={v:.6f}' for d,v in zip(SIEVES,mae)))
    for a,b in [('nested_hybrid','nested_pure_b'),('nested_hybrid','mean_curve'),('nested_pure_b','mean_curve'),('fixed_hybrid','fixed_pure_b'),('sam_only','mean_curve'),('nested_classical_pure_b','mean_curve'),('nested_hybrid','nested_classical_pure_b')]:
        if a not in errors or b not in errors: continue
        d,lo,hi=paired_bootstrap(errors[a],errors[b],seed=seed)
        comparisons.append((a,b,d,lo,hi))
        row(f'bootstrap/{a}_minus_{b}', '', f'paired soil bootstrap 95% CI; n={len(C)}, 10000 resamples, seed={seed}; mean difference={d:.6f}; lo={lo:.6f}; hi={hi:.6f}')
    pd.DataFrame(summary).to_csv(run/'summary.csv',index=False)
    pd.DataFrame(sieve,columns=['method','group','n','sieve_mm','mae_pp']).to_csv(run/'per_sieve.csv',index=False)
    pd.DataFrame(comparisons,columns=['method','reference','difference','ci_low','ci_high']).to_csv(run/'bootstrap.csv',index=False)
    # Representative soils: select by repository EMD, not unweighted MAE.
    # For 24 soils choose lower middle (12th of 24); tie-break by soil ID.
    for m in ('fixed_hybrid','nested_hybrid','nested_pure_b','nested_classical_pure_b'):
        if m not in errors: continue
        order=sorted(range(len(ids)),key=lambda i:(errors[m][i],ids[i]))
        for label,i in [('best',order[0]),('median',order[(len(order)-1)//2]),('worst',order[-1])]:
            examples.append((m,label,ids[i],float(errors[m][i])))
            row(f'{m}/example_{label}', '', f'soil={ids[i]}; EMD={errors[m][i]:.6f}; rank by EMD, median is lower middle; curve in curves.csv')
            fig,ax=plt.subplots(figsize=(4,3)); ax.semilogx(SIEVES,C[i],'-o',label='Lab'); ax.semilogx(SIEVES,pred[m][i],'--s',label='Prediction')
            ax.set(xlabel='Sieve size (mm)',ylabel='Passing (%)',ylim=(0,105),title=f'{label.title()}: {ids[i]}'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
            for ext in ('pdf','png'): fig.savefig(run/f'{m}_{label}.{ext}',dpi=200)
            plt.close(fig)
    pd.DataFrame(examples,columns=['method','rank','sample_id','emd']).to_csv(run/'representative_soils.csv',index=False)
    # Group-wise per-sieve figures, one plot per group.
    for g,mask in masks.items():
        fig,ax=plt.subplots(figsize=(5,3.2))
        for m in ('fixed_pure_b','fixed_hybrid','nested_pure_b','nested_hybrid','sam_only','nested_classical_pure_b'):
            if m in pred: ax.semilogx(SIEVES,np.abs(C[mask]-pred[m][mask]).mean(0),'-o',label=m)
        ax.set(xlabel='Sieve size (mm)',ylabel='Mean absolute error (pp)',title=f'{g.title()} soils (n={mask.sum()})'); ax.grid(alpha=.25); ax.legend(fontsize=7); fig.tight_layout()
        for ext in ('pdf','png'): fig.savefig(run/f'per_sieve_{g}.{ext}',dpi=200)
        plt.close(fig)
    with (run/'results_rows.csv').open('w',newline='',encoding='utf-8') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)
    print(pd.DataFrame(summary).round(2).to_string(index=False))
    print(pd.DataFrame(comparisons,columns=['method','reference','difference','ci_low','ci_high']).round(2).to_string(index=False))
    print('Written to',run)
    return rows


def append_rows(rows, path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=FIELDS: raise ValueError('unexpected results.csv schema')
        existing={r['run_name'] for r in reader}
    if any(r[0] in existing for r in rows): raise ValueError('duplicate run name')
    with path.open('rb') as f:
        f.seek(-1,2); ends_newline=f.read(1)==b'\n'
    with path.open('a',newline='',encoding='utf-8') as f:
        if not ends_newline: f.write('\n')
        csv.writer(f,lineterminator='\n').writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--sam-cache',type=Path)
    parser.add_argument('--classical-cache',type=Path,help='Optional: trusted classical extraction pickle for best-private pure_b comparator')
    parser.add_argument('--append-results',action='store_true',help='Append only if evaluation code is tracked and clean')
    args=parser.parse_args()
    y=config.load_config(args.config); cfg=Config.from_yaml(y)
    if y['metric']['form']!='left': raise ValueError('report uses left EMD')
    labels_path=config.kaggle_dir(y)/'Training_labels_updated.csv'
    sam=args.sam_cache or config.cache_dir(y)/'extracted_sam_vit_b_t1024_o256_ms4096_cr0.9_k3.0.pkl'
    if not sam.exists() or not labels_path.exists():
        parser.error(f'Missing inputs: need {sam} and {labels_path}; both are gitignored; ask teammate for cache/labels')
    labels=data.load_labels(labels_path.parent)
    xs=load_cache(sam,labels)
    C=np.stack([clean_curve(p) for p in labels[SIEVE_COLUMNS].to_numpy(float)])
    if len(C)!=24 or (C[:,IC]<95).sum()!=14: raise ValueError('expected 24 soils: 14 gravelly, 10 fine')
    commit,clean=provenance()
    if args.append_results and not clean: parser.error('commit script/config changes and start from a clean tracked worktree before appending results')
    config.set_seed(y['seed'])
    pred,picks=evaluate(xs,C,cfg)
    conf=f'segmenter=sam_vit_b_t1024_o256 embedder=thumb4 d_c=6.3 config={cfg} grid ranks={RANKS} alpha={ALPHAS} kappa={KAPPAS} metric=left script=scripts/erhans_final_eval.py sam_cache_sha256={digest(sam)} labels_sha256={digest(labels_path)}'
    if args.classical_cache:
        cs=load_cache(args.classical_cache,labels)
        cp,pk=evaluate(cs,C,cfg,hybrid=False)
        pred.update({k.replace('pure_b','classical_pure_b'):v for k,v in cp.items()})
        picks=picks.merge(pk.rename(columns={k:'classical_'+k for k in pk.columns if k!=ID_COLUMN}),on=ID_COLUMN,validate='one_to_one')
        conf+=f' classical_cache_sha256={digest(args.classical_cache)}'
    # A mismatch could indicate wrong/stale extracted cache/config. Do not log it silently.
    for m,expected in [('fixed_pure_b',42.97),('fixed_hybrid',42.59),('mean_curve',89.89),('fixed_classical_pure_b',42.77)]:
        if m in pred:
            score=np.mean([emd(t,p) for t,p in zip(C,pred[m])])
            if abs(score-expected)>.02: raise ValueError(f'{m}: {score:.4f} does not reproduce {expected}; verify cache and config before reporting')
    run=config.new_run_dir(y,'erhans_final_eval')
    rows=output_report(run,xs,C,pred,picks,conf,commit,y['seed'])
    if args.append_results: append_rows(rows,config.REPO_ROOT/'results/results.csv')


if __name__=='__main__':
    main()
