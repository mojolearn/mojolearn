# Learning from a stream (`mojolearn.streaming`, `src/streaming/`)

Detectors of change, Hoeffding trees and their online ensembles, with River's names. A row is seen once, and how a stream is cut
into batches changes no bit of what is learned.

## Files

| File | What it holds |
|---|---|
| `words.mojo` | the layout of a detector's record, a model's record and a launch's frame |
| `drift_cells.mojo` | ADWIN, DDM, EDDM, Page-Hinkley, KSWIN and the P-square quantile, one value at a time |
| `split_cells.mojo` | what a leaf knows of a feature, the splits it offers and their merit, Hoeffding's bound |
| `tree_cells.mojo` | the trees, one function a launch |
| `alma_cells.mojo`, `alma.mojo` | the approximate large margin algorithm: its cells and its driver |
| `cells.mojo` | one unit of a launch: what a host task's turn and a device thread run |
| `drift.mojo`, `learn.mojo` | the drivers, over `optimize/word_column.mojo` |
| `request.mojo`, `streaming_fn_entry.mojo` | the request and the C table |
| `rules_streaming.mojo` | the gradients inside a recorded program, rules 23280 to 23283 |

`progressive_val_score` is an operation of `model_selection/msel_cv_entry.mojo`, beside the incremental learning curve whose steps it takes.

## Records

A detector is one float64 array, a row a stream. A model is one float64 array: 40 settings, each feature's number of categories, then
the members one after another, each with its nodes, leaves and observers in room made at the start. Nothing is kept in the library
between two calls, so a record that is saved and read back goes on as if nothing had happened.

## Rounds

Between two splits a tree stands still. So the rows up to the next one at which a leaf seeks a split are worked through side by side:
their leaves by row, the observers by feature, the likelihoods by row and class. That is a round, and it ends exactly where one row after
another would have changed the tree, whatever the batches are. What stays serial, one unit a member, is what depends on the row before:
the labels' counts, a leaf's record of which answer was right, the detectors. Members go on side by side, but for boosting's, each of
which is given what the one before it left.

An adaptive tree or a forest reads detectors, which read the round's own answers. Where one finds a change before the round's last row,
the member is put back as it stood and the round is done again up to that row.

ALMA's rows are cut into blocks: the margins of a block by the weights that stood before it are found side by side, and one unit goes through the
rows in order, which finds a margin itself only behind a row that moved the weights. Both are one sum, so the blocks change no bit.

## Draws

Member `m` takes row `i` of the stream as often as number `i` of `RandomStream(seed, stream=m).poisson(mean)` says; a batch goes on at the
place the one before it ended. Boosting's mean is the row's own. The features a forest's leaf looks at are drawn without replacement from
the stream of its member and the count of the leaves the member has made.

## Formulas

- Hoeffding: `R sqrt(ln(1 / delta) / (2 n))`; `R` is log2 of the classes seen for the entropy, 1 for the Gini index and for a regressor's ratio,
  `sqrt 2` for Hellinger's distance.
- ADWIN's cut: `sqrt(2 m v ln(2 ln W / delta)) + 2/3 m ln(2 ln W / delta)`, `m = 1 / (n0 - least + 1) + 1 / (n1 - least + 1)`.
- KSWIN's chance, exact for two samples of one size: `2 sum_j (-1)^(j - 1) C(2n, n - j k) / C(2n, n)`.
- Naive Bayes: `d p_c / d x_f = p_c (s_cf - sum_k p_k s_kf)`, `s_cf = -(x_f - mean_cf) / variance_cf`.

## Differences from River

- `n_features` and `n_classes` are given when a model is made, and `max_leaves` is the room of a tree; a tree without room learns on and grows
  no more. No leaf is switched off.
- ADWIN keeps what is left of the window after a change, as in the paper.
- Detectors and splitters are settings (`drift_delta`, `n_splits`, `radius`) and not objects.
- Labels are 0 to `n_classes - 1`, categories 0 to `max_categories - 1`.
- `HoeffdingAdaptiveTreeClassifier` answers by its main tree alone.
- `ALMAClassifier` has `p=2` only and takes the labels 0 and 1.

## Hazards

- A whole number below 0 is never written among the answers: its word is a NaN's.
- A session's backward may hold a record in float32. Its counts survive that to 2^24; its means do not to the last bit.
- A feature of a linear leaf should be scaled: a step of `leaf_learning_rate` diverges where features are large.
