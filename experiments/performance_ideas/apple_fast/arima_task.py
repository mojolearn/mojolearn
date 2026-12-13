"""Actual AutoARIMA task-quality fixture, independent of private Kalman probes.

Through the shipped adapter (2026-12-08, lane old-python-core r3 E). Dropped column: `optimizer` (each chosen
order's n_iter_ / retcode_ / llf_), read from the old package's private list of fitted ARIMA objects
(`AutoARIMA._fitted`); the adapter's AutoARIMA keeps no such list (its public result is order_, ic_ and models).
"""
from support import consumed,binding_check

def search_cases(args):
    import numpy as np
    from mojolearn_capi import AutoARIMA
    cases={}
    for length in (129,257,509):
        rng=np.random.default_rng(883);horizon=17
        innovations=rng.normal(size=(3,length+horizon)).astype('float32')
        series=np.zeros_like(innovations)
        for t in range(1,length+horizon):  # test-only independent DGP, never runtime
            series[0,t]=.7*series[0,t-1]+innovations[0,t]
            series[1,t]=.97*series[1,t-1]+innovations[1,t]
            series[2,t]=series[2,t-1]+.08+innovations[2,t]
        train=np.ascontiguousarray(series[:,:length])
        model=AutoARIMA(train)
        def fit():
            model.search(s=1,d=range(2),p=range(3),q=range(2),P=range(1),D=range(1),Q=range(1),maxiter=20)
            model.fit(maxiter=100)
            return model.forecast(horizon)
        forecast,elapsed=consumed(fit)
        forecast=np.asarray(forecast,float)
        error=float(np.sqrt(np.mean((forecast-series[:,length:])**2)))
        cases[str(length)]=dict(contract=dict(series=3,length=length,horizon=horizon,seed=883,orders=[3,2,2],maxiter=100),
            metrics=dict(forecast_rmse=dict(value=error,rtol=.001,atol=1e-5)),fit_search_forecast_ms=elapsed,
            orders=np.asarray(model.order_).tolist(),criteria=np.asarray(model.ic_).tolist())
    return dict(binding=binding_check(),cases=cases)
