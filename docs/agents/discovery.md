# Discovery: find and describe an operation

Six commands read the catalog that comes with the package. Each is also a function of the library, in the module `catalog`,
with the same arguments: `catalog.search("sparse solve", device="gpu")`. Each answers text; `--json` (`as_json=True`) makes it
JSON.

| Command | Answers |
|---|---|
| `mojolearn search WORDS` | the operations that hold the words and pass the filters |
| `mojolearn describe PATH` | one operation: its signature, shapes, devices, derivatives, restrictions, example |
| `mojolearn example WORDS` | a whole program: a recipe by its name or by words, or an operation's own example |
| `mojolearn installed` | the package's version and counts, and whether the catalog and the library are of one build |
| `mojolearn portability` | which saved things load in which language, on which device |
| `mojolearn solvers PROPERTIES` | the optimizers that fit a problem: [Composition](composition.md) |

A seventh function, `catalog.validate`, judges a plan of several operations before you write it: [Validation](validation.md).

## Search

A word in an operation's own name counts most, then a word elsewhere in its path, a keyword, and a word of its summary. Equal
scores are listed by path, so a search gives the same list every time. A word is matched whole: `identifiable` does not find
`identifiability`, and `sensor` finds the keyword `sensor-placement`. Ask by several words for one thing (`bouncing ball event reset`);
where nothing fits, `mojolearn example` searches whole programs by the same rule.

```sh
mojolearn search "find peaks" --json
```

The JSON object is `{total, operations: [{path, kind, domain, facets, summary}]}`; `total` also counts the operations past
`--limit`.

Filters: `--domain`, `--kind`, `--device`, `--mode`, `--differentiable`, `--no-differentiable`, `--composable`,
`--no-composable`, `--facets a,b`, `--limit`. An empty query lists everything that passes them.

Facets that say what an operation takes and answers, for `--facets`:

| Facet | The operations that |
|---|---|
| `takes_program` | take a function of yours, as a saved program |
| `takes_integers`, `takes_text`, `takes_complex` | take an array of whole numbers alone, of texts, of complex numbers |
| `sparse_input`, `batched` | take a sparse matrix; take many problems in one call |
| `answers_number`, `answers_array`, `answers_integers`, `answers_object` | answer single numbers alone; an array; an array of whole numbers; an object with methods |
| `elementwise`, `repeatable`, `twice_differentiable` | work element by element; answer the same when called twice; have a second derivative |
| `backward_on_device`, `fits_on_device` | were counted to copy nothing to or from the host |
| `counted_copies`, `host_operation` | copy between host and device a number of times that a test states; run on the host, or have the host read their arrays |

A facet the catalog does not have is refused with all it has.

## Describe

```sh
mojolearn describe integrate.solve_ivp --language julia
```

The answer is one JSON object:

| Member | Content |
|---|---|
| `path`, `kind`, `doc`, `since` | what it is, and the version that first had it |
| `signature` | the call, with its defaults |
| `parameters` | `name`, `kind`, `required`, `default`, `doc`; of an array its `shape`, `rank`, `dtype` and the types it is converted from, `cast_from`, and `shape_of`, the argument whose shape it must have; of a value its `choices` where only some are taken, and its range: `minimum` or `exclusive_minimum`, `maximum` or `exclusive_maximum` |
| `dimensions` | the axes that must have one length: `{"n": ["X.0", "y.0"]}` says that the first axis of `X` is as long as that of `y` |
| `returns` | `name`, `kind`, `shape`, `dtype` of each output, its shape in the parameters' symbols; `rows`, the length of its first axis where that is another (`n // 2 + 1`); `shape_of` and `dtype_of`, the argument it takes them from |
| `methods`, `attributes` | of a class: what it does, and what it holds after a fit. Of a method of an object: `session`, the path by which a session calls it; `holds`, the arrays the object gives it, which that call is handed; `argument`, the name a parameter has there where it is another |
| `session` | of an object: the `operation` by which a session makes it, and what that answers |
| `devices`, `modes`, `facets` | where and how it runs |
| `differentiable_in` | the arguments a gradient reaches: of a class `method.argument`, and `fit` for the arrays it was fitted on; of a layer or a loss, the method of the model that holds it |
| `gradient_reason` | why there is no gradient: `integer`, `decision`, `order`, `draw`, `text`, `undefined`, `second` (it is itself a gradient, and has none of its own), or `owed` (the derivative is defined and has no rule); null where there is one |
| `gradients` | a row for each argument that holds numbers: `argument`; `derivative`, true or false; `order`, 2 where the derivative can be differentiated again; `reason`, a word of `gradient_reason` `unserved` (the rule serves other arguments), or `stops` (of a session's operation: the gradient ends there and nothing is refused); `unless`, `{"reduce": ["multiply"]}`: under these words of that argument there is no derivative |
| `vmap` | in a program that is mapped over many units: `one_call` for all of them, or `once_a_unit` |
| `composable` | `node` (a call in a session), `member` (inside another estimator) or `no` |
| `restrictions`, `host_crossings` | what it does not take; what returns to the host |
| `residency`, `residency_why` | where its arrays are on a GPU: `resident` (its verify tests count no copy to or from the host, and passed on a GPU; `resident_on` names the vendors), `written` (such a test is written and no GPU has passed it yet), `host_stated` (it does work on the host, and why), `inapplicable` (no array crosses), `missing` (nobody has counted) |
| `transfers` | what one call copies, a `word`: `zero_copy`, `counted` (with `to_device`, `from_device`, the `test` that states them, and `some_calls_make_none`), `host` (a host operation), `no_array`, `uncounted` (not known); `arguments`, the copies that giving an optional argument as a tensor adds |
| `example`, `recipes` | programs that use it |
| `see_also` | the other operations for its problem, by the problem's words: read it where you must choose |
| `program_operations` | of `optimize.UserObjective`: each operation of a session that a solver's program may hold, with its answer's shape |
| `verify` | the tests that cover it and the command that runs them |

How to read a `shape`: an axis is a symbol (`n`), a number (`2`), a formula (`n + 3`) or `=horizon`, the number you give the argument
`horizon`. Forms have " or " between them: `[n] or [n,k]`. `...` stands for any more axes: `[...,n,n]` is a stack of square matrices.

An answer may have a `rule` in place of a shape: a word (`broadcast`, `matmul`, `reduce`), or an expression of the arguments' shapes as
Python writes it. In `X[:-1] + [classes]`, `X` is the shape of `X`; `call.axis` is what you give `axis`; `unknown` is a length that only the
values decide. An argument may have a `must`, an expression that holds in every call the operation takes: `weights[-1] == F[-1]`. A row with
`undecided` says why its shape can not be known before the call. `shape_words` beside the entry says what each word and function means.

A path that only a session calls (`bayesopt.posterior`) answers the entry of the object it is a method of.

With `--language` it has three members more:

| Member | Content |
|---|---|
| `language` | the language asked for |
| `view` | the operation there: the import, how the object is made, the calls with their types, `renamed` parameters, `limitations` |
| `conventions` | what holds for every operation there: arrays, optional parameters, answers, errors, and who frees what |

Where the language does not offer the operation, `view` is null and `note` says why.

`catalog.describe` and `catalog.example` called without `language` answer for the language that calls them. The command answers
for none unless you name one.

A path that names no operation is refused with the nearest names.

## Example

```sh
mojolearn example learn_heat_diffusivity
mojolearn example "option greeks" --language python
```

Recipes are complete programs that make their own data, run in seconds and assert their result. An operation's path answers a
short program of its calls. Where there is no program in the language asked for, the one there is comes after a first line that
says so.
