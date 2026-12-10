# Time-series analysis

Shared GPU time-series primitives and estimators. `NOT_IMPLEMENTED.tsv`
are the concise source of truth for supported behavior.

```bash
mojo run -I src -I . tools/tsa/tsa_main.mojo   # from the repository root
```

Window boundaries, missing values, initialization, and accumulation order should be explicit per estimator.
