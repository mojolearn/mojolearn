# docs-site

Source for docs.mojolearn.org (Sphinx, PyData theme, MyST Markdown). Distinct from `docs/`,
which holds the project's internal engineering notes.

Publish both sites (this one and mojolearn.org) with the one command, from the mojolearn repo:

```sh
tools/publish_sites.sh --dry-run   # build and record, no deploy
tools/publish_sites.sh             # the same, then deploy both
```

It builds from the latest origin/main in its own worktrees, against the release on PyPI. To read the
documentation of a release before it is on PyPI, build it against a local build's wheels (never deployed):

```sh
tools/publish_sites.sh --dry-run --wheel-dir <dir>   # mojolearn or mojolearn-core, plus the vendor wheels
```

To build only
the docs by hand, install `requirements.txt` and the release being documented, then:

```sh
docs-site/tools/build.sh <python>   # api/*.rst from mojolearn.__all__, then Sphinx into docs-site/_site
```

The documented release is the only one published, at the site root. Prose never types a release fact:
`{{release}}`, `{{nvidia_arches}}`, `{{amd_arches}}`, `{{nvidia_examples}}` and `{{amd_examples}}` are filled
in by `conf.py` from the installed version and the vendor packages' PyPI summaries, `{{macos_minimum}}` from
`tools/ops/macos_floor.py`, and `{{estimator_count}}` and `{{function_count}}` from the library's manifest
(`tools/docs_facts.py`).

`tools/gen_api.py` places every public name on one family page; add a new module or name to
its `FAMILIES` table when it fails. Class pages use signatures from the installed package and
include inherited public methods. The autograd family links directly to the Session and Program
method references. An entry leaves `api_exclude.txt` when its name is served and tested: a verify test
with a recorded reference (`src/core/verify_coverage.tsv`, `src/core/verify_references.json`), a case the C
program replays (`src/capi/tests/`) or a passing native check (`docs/tests/latest/verdicts.tsv`); the file's
header gives the forms a line may take. `api/*.rst` are generated at every build and not tracked.
Deployed as the `mojolearn-docs` Worker (static assets) on docs.mojolearn.org.
