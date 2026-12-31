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

Each answers one text, never empty, that a command line prints as it is with a line's end after it. `as_json` (`--json`) makes it JSON.
`describe` answers JSON either way: a member a line, or the entry's own line.

## Where it is

The first of these that holds an `index.tsv`: the `directory` a call names (only there); `$MOJOLEARN_CATALOG_DIR` (only there);
`catalog/` in the library's directory; `catalog/` beside it, where the package's `models/` is; `catalog/` beside the directory
`$MOJOLEARN_MODELS_DIR` names, for a GPU library unpacked into a cache; a checkout's `build/catalog/`
(`python3 tools/ops/gen_catalog.py --out build/catalog`).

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
| `languages.tsv` | `name ...` | the languages with views |
| `languages/<language>/index.tsv` | `path offset length` | places in `languages/<language>/<domain>.jsonl`, `domain` the index's |
| `recipes.tsv` | `name title keywords path`, and `language` | a row for each language a recipe is in, the shared one (python) first; `path` from the catalog's directory |
| `portability.tsv` | `what ...`, with a header line always | the cell `any` stands for every value |

`installed` compares what `installed.json` says with what the library says of itself: every name both have, and `package_version` with the
library's version. Two that name nothing in common are not of one build.

## The search

An operation scores, for each word of the question, 10 when its own name has the word, else 8 when another part of its path does, else 4
for its keywords, else 1 for its summary; a word is a run of letters and digits, letter case apart. The highest first, equal ones by
path. A facet the generator adds is a filter at once, by its name in `facets`.

The index and the facets are read once a process and kept (a named directory's, each time). A question goes once
through about a megabyte on one core.
