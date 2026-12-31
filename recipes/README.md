# Recipes

Small complete programs, one a directory. Each makes its own data, fits or solves something in seconds, prints a short
result and asserts it. Find one with `mojolearn example "<what you want>"`, or by its `recipe.json`.

| File | What it holds |
|---|---|
| `recipe.py` | the program in Python; `recipe.rs`, `recipe.cpp`, `recipe.jl`, `recipe.R` and `recipe.go` where the recipe has them |
| `recipe.json` | `title`, `keywords`, `operations` (the paths `mojolearn describe` takes), `device` (`cpu`, `gpu` or `any`), `expects` (what the program asserts), `languages` |

Run them all, side by side:

```sh
python recipes/run_all.py                      # the Python recipes
python recipes/run_all.py --language rust      # or cpp, julia, r, go, all
python recipes/run_all.py --only same_bits
```

To add one: make `recipes/<name>/` with the program and its `recipe.json`. Read each call's signature first
(`mojolearn describe <path>`), give every random draw a seed, keep the program under 60 lines, and assert something that
fails when the answer is wrong.
