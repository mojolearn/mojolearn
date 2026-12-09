#!/usr/bin/env python3
# F05: qualification pending. Build every independent variant; device quality,
# complete-call speed, peak scratch and opponent admission remain separate gates.
# New experiment mechanisms remain opt-in; existing promoted defaults are retained.
"""Actual softmax full optimizer, line-search reach, imbalance and conditioning.

Through the shipped adapter (2026-12-08, lane old-python-core r3 E). The old text drove the estimators door's
private qn_fit / qn_decision_function entries; the same quasi-Newton fit and scores are the public
LogisticRegression (solver 'qn') now: L2 lambda .01 on the mean loss as C = 1/(lambda * n), tol 1e-4, 30
iterations, 30 line-search steps, intercept fitted, identical on both arms. The door's gradient tolerance (1e-5)
and L-BFGS memory (5) are not parameters of the public estimator; the core uses its own for both arms. Dropped:
the `reach` column and its gate (softmax_g2_reset / softmax_g2_count, the door's counters of
MOJOLEARN_SOFTMAX_FAST_G2_NARROW, removed 2026-11-09 with them, docs/TOMBSTONES.md). The fixture maker of the
deleted tools/softmax_g2_quality.py (0a1dfdf971^) is kept below unchanged.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'apple_fast'))
from support import capture_main,binding_check,consumed

CASES = {
 'r2000-d8-c2':(2000,8,2), 'r5003-d37-c5':(5003,37,5),
 'r12000-d97-c11':(12000,97,11), 'r20011-d300-c24':(20011,300,24),
 'r8000-d1500-c3':(8000,1500,3), 'r3001-d700-c40':(3001,700,40),
 'r60000-d150-c64':(60000,150,64), 'r200000-d64-c9':(200000,64,9),
}


def make(case):
    import numpy as np
    n,d,c=CASES[case];rng=np.random.default_rng(2026100411)
    teacher=rng.normal(size=(d,c))/np.sqrt(d)
    x=rng.normal(size=(n,d)).astype(np.float32)
    q=rng.normal(size=(4097,d)).astype(np.float32)
    y=np.argmax(x.astype(float)@teacher+.2*rng.normal(size=(n,c)),axis=1).astype(np.float32)
    qy=np.argmax(q.astype(float)@teacher+.2*rng.normal(size=(len(q),c)),axis=1).astype(np.float32)
    assert len(np.unique(y))==c
    return x,y,q,qy


def exercise(args):
    import numpy as np
    from mojolearn_capi import LogisticRegression
    cases={}
    for name in ('r2000-d8-c2','r5003-d37-c5','r12000-d97-c11','r3001-d700-c40'):
        x,y,q,qy=make(name)
        n,d=x.shape;c=int(y.max())+1
        # Same optimizer/stopping settings across arms. A broad condition spread
        # drives line search without changing the requested classification task.
        x[:,0]*=np.float32(64);q[:,0]*=np.float32(64)
        # Two classes: logistic loss, one score; more: softmax, one score per class.
        outputs=c if c>2 else 1
        model=LogisticRegression('l2',C=1.0/(.01*n),tol=1e-4,max_iter=30,linesearch_max_iter=30,fit_intercept=True,
                                 numeric_mode='fast')
        def fit():
            model.fit(x,y.astype('int32'))
            return np.asarray(model.coef_),np.asarray(model.intercept_)
        (coef,intercept),fit_ms=consumed(fit)
        iterations=int(np.asarray(model.n_iter_).reshape(-1)[0])
        scores,predict_ms=consumed(lambda:np.asarray(model.decision_function(q),'float32').reshape(len(q),outputs))
        assert np.isfinite(scores).all() and np.isfinite(coef).all() and np.isfinite(intercept).all()
        if c>2:
            z=scores.astype(float);z-=z.max(axis=1,keepdims=True)
            loss=float(np.mean(np.log(np.exp(z).sum(axis=1))-z[np.arange(len(q)),qy.astype(int)]))
            error=float(np.mean(np.argmax(scores,axis=1)!=qy))
        else:
            z=scores[:,0].astype(float)
            loss=float(np.mean(np.logaddexp(0,z)-qy*z))
            error=float(np.mean((z>0)!=qy))
        cases[name]=dict(contract=dict(shape=[n,d,c],stopping=[1e-4,1e-5,30],regularization=.01),
            metrics=dict(logloss=dict(value=loss,rtol=1e-3,atol=1e-6),misclassification=dict(value=error,rtol=0,atol=.002)),
            iterations=iterations,fit_ms=fit_ms,predict_ms=predict_ms)
    return dict(binding=binding_check(),cases=cases)
if __name__=='__main__':capture_main(exercise)
