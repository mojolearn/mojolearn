# Rank items within queries

Pass one contiguous group of rows per query and supply one query ID per row.
For integer relevance grades from 0 to 30, use
`GradientBoosting(loss_function="lambdarank")` or `GradientBoosting(loss_function="rank_xendcg")`
(both are LightGBM's objectives; CatBoost has no loss of those names).
Both objectives support symmetric, depth-wise and leaf-wise trees. Set
`grow_policy="Lossguide"` for leaf-wise growth and `cat_features` for categorical
columns. Pass `eval_set=(X_valid, relevance_valid, query_ids_valid)` and
`eval_at=k` to select the best iteration by mean held-out NDCG@k. The default
cutoff is 30. `test_loss_curve_` reports one minus this score. `predict` returns
a score per item and `loss_curve_` reports one minus training NDCG@30.

Use `loss_function="QuerySoftMax"` for nonnegative, real-valued relevance. Pass query IDs
and optional per-row weights. The training curve reports the weighted mean
negative log probability at CatBoost's default scale and curvature regularization.
It accepts numeric features on symmetric trees and takes its query groups from the training set.

For `QueryRMSE`, `PairLogit`, and `YetiRank`, specify categorical columns on the
estimator and supply the validation set's own query IDs when fitting.

```python
ranker = mojolearn.GradientBoosting(loss_function="QueryRMSE", cat_features=[0])
ranker.fit(X_train, relevance, group_id=query_ids,
           eval_set=(X_valid, valid_relevance, valid_query_ids))
```
