# Discovery: find and describe an operation

Five commands read the catalog that comes with the package. Each is also a function of the library, in the module `catalog`,
with the same arguments: `catalog.search("sparse solve", device="gpu")`. Each answers text; `--json` (`as_json=True`) makes it
JSON.

| Command | Answers |
|---|---|
| `mojolearn search WORDS` | the operations that hold the words and pass the filters |
| `mojolearn describe PATH` | one operation: its signature, shapes, devices, derivatives, restrictions, example |
| `mojolearn example WORDS` | a whole program: a recipe by its name or by words, or an operation's own example |
| `mojolearn installed` | the package's version and counts, and whether the catalog and the library are of one build |
| `mojolearn portability` | which saved things load in which language, on which device |

## Search

A word in an operation's own name counts most, then a word elsewhere in its path, a keyword, and a word of its summary. Equal
scores are listed by path, so a search gives the same list every time.

```sh
mojolearn search "find peaks" --json
```

The JSON object is `{total, operations: [{path, kind, domain, facets, summary}]}`; `total` also counts the operations past
`--limit`.

Filters: `--domain`, `--kind`, `--device`, `--mode`, `--differentiable`, `--no-differentiable`, `--composable`,
`--no-composable`, `--facets a,b`, `--limit`. An empty query lists everything that passes them.

## Describe

```sh
mojolearn describe integrate.solve_ivp --language julia
```

The answer is one JSON object:

| Member | Content |
|---|---|
| `path`, `kind`, `doc`, `since` | what it is, and the version that first had it |
| `signature` | the call, with its defaults |
| `parameters` | `name`, `kind`, `required`, `default`, `shape`, `dtype`, `doc`, and `choices` where only some values are taken |
| `returns` | `name`, `kind`, `shape`, `dtype` of each output |
| `methods`, `attributes` | of a class: what it does, and what it holds after a fit |
| `devices`, `modes`, `facets` | where and how it runs |
| `differentiable_in` | the arguments a gradient reaches: of a class `method.argument`, and `fit` for the arrays it was fitted on; of a layer or a loss, the method of the model that holds it |
| `gradient_reason` | why there is no gradient: `integer`, `decision`, `order`, `draw`, `text`, `undefined`, `second` (it is itself a gradient, and has none of its own), or `owed` (the derivative is defined and has no rule); null where there is one |
| `composable` | `node` (a call in a session), `member` (inside another estimator) or `no` |
| `restrictions`, `host_crossings` | what it does not take; what returns to the host |
| `residency`, `residency_why` | where its arrays are on a GPU: `resident` (its verify tests count no copy to or from the host, and passed on a GPU; `resident_on` names the vendors), `written` (such a test is written and no GPU has passed it yet), `host_stated` (it does work on the host, and why), `inapplicable` (no array crosses), `missing` (nobody has counted) |
| `example`, `recipes` | programs that use it |
| `verify` | the tests that cover it and the command that runs them |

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
