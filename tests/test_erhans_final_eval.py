"""Regression checks for Lane D evaluation (synthetic soils; no dataset needed)."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from soilgsd.config import Config
from soilgsd.path_a import CoarseResult

spec = importlib.util.spec_from_file_location('erhans_final_eval',Path(__file__).resolve().parents[1]/'scripts/erhans_final_eval.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_paired_bootstrap_constant_difference():
    a=np.arange(24.)
    assert mod.paired_bootstrap(a+3,a)==(3.,3.,3.)


def test_sam_baseline_boundary_and_empty_fallback():
    c=np.array([np.linspace(0,100,11),np.linspace(10,100,11)])
    m=c.mean(0)
    cfg=Config()
    np.testing.assert_allclose(mod.sam_only(c,CoarseResult(),cfg),m)
    g=CoarseResult(np.array([6.3,10.,40.]),np.ones(3),np.ones(3),100.)
    p=mod.sam_only(c,g,cfg)
    np.testing.assert_allclose(p[:mod.IC+1],m[:mod.IC+1])
    assert p[-1]==100 and np.all(np.diff(p)>=0)
    np.testing.assert_allclose(p[mod.IC+1],m[mod.IC]+(100-m[mod.IC])*2/3)


def test_nested_outer_label_never_changes_its_prediction(monkeypatch):
    monkeypatch.setattr(mod,'RANKS',(2,3))
    monkeypatch.setattr(mod,'ALPHAS',(1.,10.))
    monkeypatch.setattr(mod,'KAPPAS',(1.,3.))
    rng=np.random.default_rng(8)
    X=[SimpleNamespace(sample_id=f'S{i}',feats=rng.normal(size=5),coarse=CoarseResult()) for i in range(6)]
    C=np.cumsum(rng.dirichlet(np.ones(11),size=6),axis=1)*100
    C[:,-1]=100
    p1,k1=mod.evaluate(X,C,Config())
    C[0]=np.linspace(0,100,11)**2/100
    p2,k2=mod.evaluate(X,C,Config())
    for k in p1: np.testing.assert_allclose(p1[k][0],p2[k][0],rtol=0,atol=1e-9)
    assert k1.iloc[0].equals(k2.iloc[0])
    for p in p2.values():
        assert p.shape==(6,11) and np.all(np.diff(p,axis=1)>=0)
