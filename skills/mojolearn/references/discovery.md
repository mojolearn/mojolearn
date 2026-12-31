# Find and describe an operation

Every command also exists as a function of the library, `catalog.search`, `catalog.describe`, `catalog.example`,
`catalog.installed` and `catalog.portability`, in every language. Add `--json` for an answer a program reads.

## Search

```sh
mojolearn search "ridge regression"
mojolearn search "adjoint" --differentiable --kind function --limit 10 --json
mojolearn search "" --domain integrate            # everything in a module
```

A line is the path, the kind and a summary, the best match first. The filters:

| Filter | Keeps the operations that |
|---|---|
| `--domain NAME` | begin with this module |
| `--kind function` or `estimator` | are of this kind |
| `--device gpu` or `cpu` | run on this device |
| `--mode identical` or `fast` | have this numeric mode |
| `--differentiable` | have a derivative in some argument |
| `--composable` | can be part of a composed program or model |
| `--facets a,b` | have every facet named: `sparse_input`, `batched`, `seeded`, `fits_on_device`, `has_example`, `verified`, `program_capturable` |
| `--limit N` | come first; 20 without it |

Search with the reference library's own name (`solve_ivp`, `find_peaks`, `StandardScaler`) or with what the operation does.
No match: use fewer words, then drop filters one at a time.

## Describe

```sh
mojolearn describe integrate.solve_ivp --language julia --json
```

| Field | Use it for |
|---|---|
| `signature`, `parameters` | the call: names, order, `required`, `default`, `shape`, `dtype`, `choices` |
| `returns` | the names, shapes and types that come back |
| `methods`, `attributes` | what a class can do, and what it holds after a fit |
| `devices`, `modes` | where it runs |
| `differentiable_in` | the arguments a gradient reaches: of a class `method.argument`, and `fit` for the arrays it was fitted on |
| `gradient_reason` | why there is no gradient (`owed`: the derivative is defined and has no rule; `second`: it is itself a gradient); null where there is one |
| `composable` | `node`: a call in a session; `member`: a step or setting of another estimator; `no` |
| `restrictions`, `host_crossings` | what it does not take, and what returns to the host |
| `example`, `recipes` | a program to start from |
| `verify` | the tests that cover it, and the command that runs them |
| `view` | with `--language`: the import, the construction, the calls with their types, `renamed` parameters and `limitations` in that language |
| `conventions` | with `--language`: arrays, optional parameters, answers, errors and lifetimes, the same for every operation of it |

A path that names nothing is refused with the nearest names. `view` is null, with a `note`, where the language does not
offer the operation: do not write the call. As a function, `catalog.describe` answers for the language that calls it when
`language` is not given.

## Example

`mojolearn example` takes a recipe's name, an operation's path or words, and prints a whole program that asserts its own
result; an operation without a recipe answers a short program of its own calls. With `--language` it is in that language, or
its first line says that there is none. Change its data and keep its structure.

## Portability

```sh
mojolearn portability --what model --from-language python --to-language rust
```

It says which saved things load where. An answer of `unknown` means that nothing records it: do not promise it.
