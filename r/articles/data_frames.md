# Fitting from a data frame or tibble

Every Mojolearn estimator in R takes a numeric matrix, a `data.frame` or a tibble wherever it takes `X`: in
`fit()`, `predict()`, `transform()`, `predict_proba()`, `score()` and the other methods. A tibble and a grouped
data frame are data frames, so everything below applies to them too. Nothing extra is installed: the package reads
the table you already have. A `data.table` is a data frame too and is read the same way.

```r
library(mojolearn)

houses <- data.frame(area = c(50, 72, 95, 120), rooms = c(2L, 3L, 4L, 5L))
price <- c(210, 290, 360, 455)

model <- fit(ridge(), houses, price)
predict(model, houses)
```

The package runs on the core library it was installed against: the CPU library by default. `mojolearn_column()`
says which device and numeric mode that is.

## How a table is read

- A table is read in its column order into one numeric matrix. Double and integer columns are read as numbers;
  logical columns are read as 1 (`TRUE`) and 0 (`FALSE`), as `as.matrix()` and `model.matrix()` read them.
- A table with character or factor columns is passed to the core column by column, without making a matrix: number
  columns where they are, a factor by its codes and levels, a character column laid out once as text (`NA` is the
  missing category). Gradient boosting (`gradient_boosting()`) reads the
  columns its `cat_features` names as categories, and the fitted model keeps those categories, so `predict()` takes
  the same kind of table. `one_hot_encoder()`, `ordinal_encoder()` and `target_encoder()` encode a text or factor column,
  alone or as a step of a `pipeline()` or a `column_transformer()`. Every other estimator takes numbers only and refuses
  a text or factor column in the core's words; encode it first, with one of those or with `stats::model.matrix()`.
- The table is read during the call only; the model keeps its own copy of what it learned.
- Any other column is refused with its name: a `Date` or date-time, a list column, a `bit64::integer64` column.

```r
houses$style <- factor(c("flat", "house", "flat", "house"))
fit(ridge(), houses, price)
#> Error: TypeError: mojolearn: X column ... holds text, Python cells or categories; this estimator takes X as numbers ...
```

- A one-column table is one feature. A table with no rows is passed on and refused by the estimator in its own
  words ("Found array with 0 sample(s) ...").
- A classifier's outcome `y` may be a factor, a character or logical vector, or numeric labels. The classes are the
  labels sorted as scikit-learn sorts them (`classes_`; text by code point, so `"B"` comes before `"a"`). A factor is
  read as its labels: its classes follow that sorted order, not the factor's level order, and a level with no row is
  not a class. `predict()` returns a factor whose levels are the classes, and the columns of `predict_proba()` are
  named by them, in that order. A logical outcome is predicted back as `TRUE` / `FALSE`.

## Column names

A model fitted from a table with column names remembers them, as scikit-learn's `feature_names_in_` does. A later
call with a named table is matched to them **by name**:

- the same names in another order are put back in the fitted order (no copy is made when the order already
  matches);
- a missing name, a name the fit did not see, or a name given twice is refused, naming each one:

```r
model <- fit(ridge(), houses[, c("area", "rooms")], price)
predict(model, houses[, c("rooms", "area")])     # the same predictions as houses[, c("area", "rooms")]
predict(model, data.frame(area = 80, floor = 2))
#> Error: newdata's columns do not match the names this Ridge was fitted with (missing: 'rooms'; not seen at fit: 'floor')
```

- A matrix without column names is taken by position, as is any table given to a model that was fitted without
  names. A named matrix is matched by name like a data frame.
- `inverse_transform()` reads the transformed columns and `solve_model()` the right-hand sides, so their input is
  always taken by position.
- The names are part of the model: `mojolearn_save_state()` and `mojolearn_restore_state()` keep them.
- `coef()` of a linear model is named by the fitted columns: `(Intercept)`, then one coefficient per column.

## Row names in the output

Every output keeps the row names of the input, when the table has row names of its own (a tibble never does):

- `predict()` returns a vector named by the rows (a factor for a classifier, cluster numbers from 1 for a
  clustering model);
- `transform()` and `predict_proba()` return a matrix with those row names. A transform that keeps one column per
  input column (a scaler) also keeps the column names; any other transform has unnamed columns.

## Missing and infinite values

R's `NA` (in a double, integer or logical column) reaches the estimator as NaN. What happens next is the
estimator's own rule, the same in every language Mojolearn serves:

- most estimators refuse NaN and infinite values, in their own words; when the input held `NA`, the message also
  says so:

```r
houses <- data.frame(area = c(50, NA, 95, 120), rooms = c(2L, 3L, 4L, 5L))
fit(linear_regression(), houses, price)
#> Error: Input X contains NaN or infinity (LinearRegression). [R: X holds NA, which reaches the core as NaN; remove or
#> impute those rows first, for example with simple_imputer()]
```

- the scalers and the imputers take NaN as a missing value: it is ignored when fitting and stays missing in the
  output (`simple_imputer()` fills it).
