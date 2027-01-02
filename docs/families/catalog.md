# The catalog of operations (`mojolearn.catalog`)

What the library can do, found and described by a program. The answers come from data files the package ships; no library compiles any
of it. Code: `src/catalog/`; schema: `src/core/schema/functions/catalog.json`; verify tests:
`src/core/schema/verify_lanes.d/catalog_w1211.json`; native check: `src/checks/native_tests/catalog_check.mojo`; the unit `catalog`.

| public name | command | what it answers |
|---|---|---|
| `catalog.search` | `mojolearn search WORDS` | the operations that hold the words and pass the filters |
| `catalog.describe` | `mojolearn describe PATH` | one operation's entry, and with `language` that language's view of it |
| `catalog.example` | `mojolearn example WORDS` | a recipe, or an operation's own short program |
| `catalog.installed` | `mojolearn installed` | what the package is, and whether its catalog is this library's |
| `catalog.portability` | `mojolearn portability` | which saved things move between languages, devices, vendors and versions |
| `catalog.validate` | none (it takes a JSON text) | which step of a composition described as JSON does not fit the ones before it, and what would |
| `catalog.solvers` | `mojolearn solvers PROPERTIES` | the optimizers that fit a problem stated by its properties, the best first, and why each other one does not |

Each answers one text, never empty, that a command line prints as it is with a line's end after it. `as_json` (`--json`) makes it JSON.
`describe` answers JSON either way: a member a line, or the entry's own line. A call of `describe` or `example` from a language's
package that names no `language` asks for that language (the schema's `adapter_language`; `plan.own_language`); the command lines ask
for none unless told, and so do C and Mojo callers, whose calls are the core's own.

## Where it is

The first of these that holds an `index.tsv`: the `directory` a call names (only there); `$MOJOLEARN_CATALOG_DIR` (only there);
`catalog/` in the library's directory; `catalog/` beside it, where the package's `models/` is; `catalog/` beside the directory
`$MOJOLEARN_MODELS_DIR` names, for a GPU library unpacked into a cache; a checkout's `build/catalog/`
(`python3 tools/ops/gen_catalog.py --out build/catalog`, then `python3 tools/ops/gen_catalog_languages.py --out build/catalog`).

The Python wheel carries Python's views alone, the MATLAB toolbox MATLAB's, the native archive, which every other language's package
installs, all of them (`tools/ops/package_parts.py`).

## The files

UTF-8 text, a line a record, a tab between the cells. A file may begin with a header line, which is known by its first cell being the
first column's name; its columns are then read by their names, in any order, and others may stand among them. Without one the columns are
those below, in that order. A line with fewer cells than columns is refused, naming it.

| file | columns | |
|---|---|---|
| `index.tsv` | `path kind domain facets shard offset length summary keywords` | `facets` a decimal number, the sum of 2^bit; `offset` and `length` in bytes, with or without the line's end |
| `facets.tsv` | `bit name meaning` | `bit` the place, 0 to 61, not the power |
| `shards/<shard>` | JSON, one object a line | the entry `describe` answers |
| `installed.json` | one JSON object | `format`, the catalog's own format number (a search or a description of a catalog of another one is refused; none is taken as this library's), `package_version`, the description's hash, counts, the documentation's version |
| `languages.tsv` | `name ...` | the languages; one it does not list is refused |
| `languages/<language>/language.json` | one JSON object | what holds for every operation there: `conventions` of a description, and the forms (`make`, `run`, `keep`, `comment`, each with one `%s`) an example is built from |
| `languages/<language>/<domain>.jsonl` | JSON, one object a line | what is spelled for one operation alone: `import`, `construct`, `calls`, `run`, `keep`, `renamed`, `limitations`; one that is empty or that `language.json` says is absent |
| `languages/<language>/index.tsv` | `path offset length` | places in `languages/<language>/<domain>.jsonl`, `domain` the index's |
| `recipes.tsv` | `name title keywords path`, and `language` | a row for each language a recipe is in, the shared one (python) first; `path` from the catalog's directory |
| `portability.tsv` | `what ...`, with a header line always | the cell `any` stands for every value |
| `solver_methods.tsv` | `path method needs takes best_for most why`, with a header line always | the optimizers in the order of preference; the words of the three middle cells are properties, commas between, `-` for none |
| `solver_properties.tsv` | `name kind meaning`, with a header line always | `kind` is `must` (a method that does not take it is left out), `structure` (a form some methods need) or `wish` (it only ranks) |

To add an optimizer or a property: a row of `src/core/schema/solver_methods.tsv` or `solver_properties.tsv`. The generator refuses a path,
a method or a property that is none.

`catalog.validate` reads the entries alone: `dimensions` and the shapes' symbols say which axes must agree, `gradients` which arguments a
gradient passes, `choices` and the ranges what a value may be. What an entry does not say is answered as unknown.

Two tables hold what a schema row can not, and the generator writes them into the entries:

| Table | A line |
|---|---|
| `src/core/schema/call_facts.tsv` | a shape or a range that the core's own admission decides, with the file that decides it and words of that file |
| `src/core/schema/session_operations.tsv` | a session's own operation: its numbers in a captured program, its arrays in the operands' order, and its answer's shape or the rule of it (`src/catalog/answer_shapes.mojo`) |

Two members of an entry come from elsewhere. `see_also` holds the other operations that serve a problem, by the problem's words: a line a
problem of `src/core/schema/see_also.tsv`, whose paths the generator checks. `program_operations`, of `optimize.UserObjective` alone, is
what a solver's program may hold: the names in the evaluator's own refusal (`_language` of `src/usermodel/lower.mojo`), which the generator
holds to the operation codes that the evaluator reads.

What the words of a shape mean (a rule such as `broadcast`, an operator such as `conv:l:k:0:1`, a count such as `[*c]`) is said once, in
`SHAPE_WORDS` of `tools/ops/gen_catalog.py`; the catalog has them as `shape_words.tsv`, and `catalog.describe` puts those that an entry uses beside
it. `python3 tools/ops/gen_catalog.py --facts FILE` counts the operations that state every shape, some or none, and lists the arrays that do not. Every
answer that can have axes is counted, whatever its class word (`array`, `data`, `tensor`); one number, a text or an object has none.

What holds for many operations is said once. A function whose row declares it elementwise answers the broadcast of its arrays; a line with
stars speaks of a method of every law (`stats.*.rvs`), and the name `->*` of every answer that no line names; a class's array without a shape
has the count of axes that its schema states; a value that the schema calls a list of numbers, and that may be an array, says its
count alone (`[*widths_0]`), for the core reads a row and a column alike.

A class has lines of its own, written with parentheses: `cluster.KMeans()` for its constructor, `cluster.KMeans().fit` for a method and
`embedding.Embedding.from_pretrained()` for a named constructor.

A `rule` that is no word of `SHAPE_WORDS`, and every `must`, is an expression: a part of Python over the arguments' shapes, which
`src/catalog/shape_expression.mojo` reads and the generator checks. A list of arrays stays a list when it holds one. What the values decide
is `unknown`, and nothing is judged by it. A new function of the language is added there and in `SHAPE_WORDS` and `FUNCTIONS` together, and
needs a line of the table that uses it.

`tools/tests/test_gen_catalog.py` fails when the words of a line are no longer in the file it names, so an admission that changes takes its
line with it. To describe a new function that reads an array's rank at the call, add its lines there.

In `solver_methods.tsv` the cell `most` is a count of variables that arithmetic gives (the matrix a method holds, the grid it makes), or `-`.
What a method is merely slow at is no limit: it is said by `many_variables` in `best_for` of the methods that are not.

`installed` compares what `installed.json` says with what the library says of itself: every name both have, and `package_version` with the
library's version. Two that name nothing in common are not of one build.

## The search

An operation scores, for each word of the question, 10 when its own name has the word, else 8 when another part of its path does, else 4
for its keywords, else 1 for its summary; a word is a run of letters and digits, letter case apart. The highest first, equal ones by
path. A facet the generator adds is a filter at once, by its name in `facets`.

A word is matched whole, so what an operation is looked for by is said in its schema row's `keywords`: of an estimator, of a function,
and of an object of a function file (`PINN`, `EquationSystem`), whose row is its own line of the index. State the words of the problem
(`bouncing-ball`, `calibration`), not of the method's name, which the path has; a hyphen cuts a keyword into words that are each found.

The index and the facets are read once a process and kept (a named directory's, each time). A question goes once
through about a megabyte on one core.
