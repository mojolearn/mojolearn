#!/usr/bin/env bash
# Publish docs.mojolearn.org and mojolearn.org: one command, run by hand (nothing schedules it).
#
#   tools/publish_sites.sh [--dry-run [--wheel-dir <dir>]]
#
# --wheel-dir <dir> (with --dry-run only): build the docs against a local build's wheels in <dir> (for example
# the wheels of tools/release.py candidate) instead of the PyPI release, so the documentation of a release can
# be read before it is published. pip installs mojolearn (or, with no such wheel, mojolearn-core) from <dir>,
# its dependencies from PyPI; the pages name the wheel's version with any .dev / +local part dropped; the GPU
# architectures come from the Summary of the mojolearn-nvidia and mojolearn-amd wheels in <dir> (or from
# MOJOLEARN_DOCS_NVIDIA_ARCHES / MOJOLEARN_DOCS_AMD_ARCHES). Nothing built this way is deployed.
#
# Builds from the LATEST origin/main of both repos, in this command's own build worktrees, so the state of
# your checkouts never matters:
#   1. fetch both repos; reset the build worktrees to origin/main; print both commits
#   2. version: the latest mojolearn on PyPI (warns if capi/VERSION.txt at origin/main differs)
#   3. docs: install that release (and docs-site/requirements.txt) into the docs venv, then
#      docs-site/tools/build.sh -> <mojolearn worktree>/docs-site/_site
#   4. site: mojolearn.org tools/build.sh -> measurements.json from the mojolearn origin/main boards,
#      astro build -> <mojolearn.org worktree>/dist, then the Go module's go-import tag (docs-site/mojolearn_org)
#   5. build record (version, both commits, UTC time) as /build.json on both sites and in the run's log dir
#   6. deploy both with wrangler (skipped by --dry-run)
#
# Settings (environment, with defaults):
#   MOJOLEARN_SITES_WORK   ~/.cache/mojolearn-sites   build worktrees, docs venv, logs/<UTC stamp>/
#   MOJOLEARN_ORG_REPO     <mojolearn main checkout>/../mojolearn.org   a clone of mojolearn.org (git objects only)
#   MOJOLEARN_DOCS_PYTHON  python3                    interpreter that creates the docs venv
# wrangler uses your Cloudflare login (wrangler login) or CLOUDFLARE_API_TOKEN.
set -euo pipefail

usage() { sed -n 2,28p "$0"; }
DRY=0
WHEEL_DIR=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --wheel-dir) [ "$#" -ge 2 ] || { usage >&2; exit 2; }; WHEEL_DIR="$2"; shift ;;
    --wheel-dir=*) WHEEL_DIR="${1#--wheel-dir=}" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done
if [ -n "$WHEEL_DIR" ]; then
  [ "$DRY" = 1 ] || { echo "publish_sites: --wheel-dir builds unpublished wheels and is allowed with --dry-run only" >&2; exit 2; }
  [ -d "$WHEEL_DIR" ] || { echo "publish_sites: no wheel directory $WHEEL_DIR" >&2; exit 2; }
  WHEEL_DIR="$(cd "$WHEEL_DIR" && pwd)"
fi

HERE="$(cd "$(dirname "$0")" && pwd)"
ML_REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
ML_MAIN="$(git -C "$ML_REPO" worktree list --porcelain | sed -n '1s/^worktree //p')"
ORG_REPO="${MOJOLEARN_ORG_REPO:-$(dirname "$ML_MAIN")/mojolearn.org}"
WORK="${MOJOLEARN_SITES_WORK:-$HOME/.cache/mojolearn-sites}"
DOCS_PY="${MOJOLEARN_DOCS_PYTHON:-python3}"
ML_WT="$WORK/mojolearn"
ORG_WT="$WORK/mojolearn.org"
VENV="$WORK/docs-venv"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOGS="$WORK/logs/$STAMP"
mkdir -p "$LOGS"

[ -d "$ORG_REPO/.git" ] || [ -f "$ORG_REPO/.git" ] || { echo "publish_sites: no mojolearn.org clone at $ORG_REPO (set MOJOLEARN_ORG_REPO)" >&2; exit 2; }

# step <name> <command...>: full output to $LOGS/<name>.log; on failure, its last lines and the log path.
# The command runs in a subshell with errexit on (not under `if`, where bash would ignore errexit).
step() {
  local name=$1 rc; shift
  printf '== %-15s ' "$name"
  set +e
  ( set -e; "$@" ) > "$LOGS/$name.log" 2>&1
  rc=$?
  set -e
  if [ "$rc" -eq 0 ]; then
    echo "ok"
  else
    echo "FAILED (rc=$rc), log: $LOGS/$name.log"
    tail -n 20 "$LOGS/$name.log" | cut -c1-240
    exit "$rc"
  fi
}

# A build worktree of <repo> at <dir>, detached at a freshly fetched origin/main, with nothing else in it.
# <sparse...>: directories to check out (the whole tree when none are given).
fresh_worktree() {
  local repo=$1 dir=$2; shift 2
  git -C "$repo" fetch --quiet --tags origin main
  git -C "$repo" worktree prune
  if [ ! -e "$dir/.git" ]; then
    rm -rf "$dir"
    git -C "$repo" worktree add --quiet --detach --no-checkout "$dir" origin/main
    if [ "$#" -gt 0 ]; then git -C "$dir" sparse-checkout set "$@"; fi
  fi
  git -C "$dir" checkout --quiet --detach --force origin/main
  git -C "$dir" reset --quiet --hard origin/main
  git -C "$dir" clean -ffdxq
}

echo "publish_sites: $( [ "$DRY" = 1 ] && echo DRY RUN, no deploy || echo build and deploy ); logs in $LOGS"
step fetch-mojolearn fresh_worktree "$ML_REPO" "$ML_WT" docs-site python_capi src/capi
step fetch-org fresh_worktree "$ORG_REPO" "$ORG_WT"
ML_SHA="$(git -C "$ML_WT" rev-parse HEAD)"
ORG_SHA="$(git -C "$ORG_WT" rev-parse HEAD)"
echo "   mojolearn     origin/main $ML_SHA"
echo "   mojolearn.org origin/main $ORG_SHA"

REPO_VERSION="$(git -C "$ML_WT" show "$ML_SHA:src/capi/VERSION.txt" 2>/dev/null | tr -d '[:space:]')"
if [ -n "$WHEEL_DIR" ]; then
  # The one version of the mojolearn / mojolearn-core wheels in the directory (file names keep a +local part).
  VERSIONS="$(find "$WHEEL_DIR" -maxdepth 1 -name '*.whl' -exec basename {} \; \
              | sed -n -E 's/^mojolearn(_core)?-([^-]+)-.*\.whl$/\2/p' | sort -u)"
  [ "$(printf '%s\n' "$VERSIONS" | grep -c .)" = 1 ] \
    || { echo "publish_sites: need exactly one mojolearn version among the wheels in $WHEEL_DIR, found: ${VERSIONS:-none}" >&2; exit 2; }
  VERSION="$VERSIONS"
  # capture then test, never `| grep -q` under pipefail (a SIGPIPE read a present wheel as absent); `sed -n 1p`, not
  # `head -n 1`, below for the same reason (under set -e the SIGPIPE ended the script; tools/ops/check_pipefail_pipes.py)
  if _main_whls=$(find "$WHEEL_DIR" -maxdepth 1 -name "mojolearn-$VERSION-*.whl") && grep -q . <<< "$_main_whls"; then INSTALL_NAME=mojolearn; else INSTALL_NAME=mojolearn-core; fi
  # conf.py reads the vendor packages' architectures from PyPI for a released version; an unpublished wheel's
  # come from the Summary of its vendor wheels ("... binaries for mojolearn <version> (<arch>, <arch>); ...").
  for vendor in nvidia amd; do
    env_name="MOJOLEARN_DOCS_$(printf '%s' "$vendor" | tr '[:lower:]' '[:upper:]')_ARCHES"
    [ -n "${!env_name:-}" ] && continue
    whl="$(find "$WHEEL_DIR" -maxdepth 1 -name "mojolearn_${vendor}-$VERSION-*.whl" | sed -n 1p)"
    [ -n "$whl" ] || { echo "publish_sites: no mojolearn-$vendor $VERSION wheel in $WHEEL_DIR; set $env_name (\"sm_89\" or \"a,b\")" >&2; exit 2; }
    arches="$(unzip -p "$whl" '*.dist-info/METADATA' | sed -n -E 's/^Summary: .*mojolearn [0-9][^ ]* \(([^)]*)\).*/\1/p' | sed -n 1p | tr -d ' ')"
    [ -n "$arches" ] || { echo "publish_sites: no architecture list in the Summary of $whl; set $env_name" >&2; exit 2; }
    export "$env_name=$arches"
  done
  echo "   release       $VERSION (local wheels in $WHEEL_DIR, installing $INSTALL_NAME); origin/main _version.py says ${REPO_VERSION:-?}"
  echo "   GPU arches    nvidia: $MOJOLEARN_DOCS_NVIDIA_ARCHES; amd: $MOJOLEARN_DOCS_AMD_ARCHES"
else
  VERSION="$(curl -fsS --max-time 30 https://pypi.org/pypi/mojolearn/json | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["info"]["version"])')"
  INSTALL_NAME=mojolearn
  echo "   release       $VERSION (PyPI); origin/main _version.py says ${REPO_VERSION:-?}"
  if [ "$VERSION" != "$REPO_VERSION" ]; then
    echo "   note: the docs and site describe the PyPI release $VERSION; origin/main is at ${REPO_VERSION:-?}"
  fi
fi
# The release the pages name (docs-site/conf.py drops the same parts): the PyPI version as it is.
DOC_RELEASE="$(printf '%s' "$VERSION" | sed -E 's/(\.dev[0-9]*)?(\+.*)?$//')"

python3 -I - "$WORK/build.json" "$DOC_RELEASE" "$ML_SHA" "$ORG_SHA" "$VERSION" "$WHEEL_DIR" <<'PY'
import datetime, json, sys
out, version, ml, org, installed, wheel_dir = sys.argv[1:]
record = {"version": version, "mojolearn_commit": ml, "mojolearn_org_commit": org, "boards_commit": ml,
          "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
          "built_by": "mojolearn tools/publish_sites.sh"}
if wheel_dir:  # a dry run against a local build's wheels: say what was installed, from where
    record.update(installed_version=installed, wheel_dir=wheel_dir)
json.dump(record, open(out, "w"), indent=2)
PY
cp "$WORK/build.json" "$LOGS/build.json"

docs_venv() {
  [ -x "$VENV/bin/python" ] || "$DOCS_PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --quiet --upgrade pip
  if [ -n "$WHEEL_DIR" ]; then
    # the local wheels (--find-links), their dependencies from PyPI; a mojolearn installed earlier in the same
    # venv (a release, or another local build of the same version) is removed first
    "$VENV/bin/python" -m pip uninstall --quiet --yes mojolearn mojolearn-core mojolearn-nvidia mojolearn-amd
    "$VENV/bin/python" -m pip install --quiet --find-links "$WHEEL_DIR" \
      -r "$ML_WT/docs-site/requirements.txt" "$INSTALL_NAME==$VERSION"
  else
    "$VENV/bin/python" -m pip install --quiet -r "$ML_WT/docs-site/requirements.txt" "mojolearn==$VERSION"
  fi
  local got
  got="$("$VENV/bin/python" -I -c 'import mojolearn; print(mojolearn.__version__)')"
  [ "$got" = "$VERSION" ] || { echo "docs venv has mojolearn $got, expected $VERSION"; return 1; }
}
step docs-venv docs_venv
step docs-build bash "$ML_WT/docs-site/tools/build.sh" "$VENV/bin/python"
cp "$WORK/build.json" "$ML_WT/docs-site/_site/build.json"
echo "   docs: $(find "$ML_WT/docs-site/_site" -type f | wc -l | tr -d ' ') files; Sphinx warnings: $(wc -l < "$ML_WT/docs-site/_build/warnings.log" | tr -d ' ') ($ML_WT/docs-site/_build/warnings.log)"
step site-build bash "$ORG_WT/tools/build.sh" "$ML_WT" "$ML_SHA" "$WORK/build.json"
grep -h -i -E 'warn' "$LOGS/site-build.log" | grep -v -i -E 'npm warn (deprecated|config)' | head -n 5 | cut -c1-240 || true

# THE GO MODULE'S DISCOVERY (docs/release/GO.md). `go get mojolearn.org/go/mojolearn` asks
# https://mojolearn.org/go/mojolearn?go-get=1 for a <meta name="go-import"> and reads "mojolearn.org git
# https://github.com/mojolearn/mojolearn": the repository's root is mojolearn.org, and the module is its subdirectory
# go/mojolearn, tagged go/mojolearn/v<version>. Because that prefix is shorter than the path asked, the go command
# checks the prefix's own page (https://mojolearn.org/?go-get=1) for the same tag, and a `go get` of the path also asks
# the shorter candidates (mojolearn.org/go): every one answers the same tag. The pages are in this repository
# (docs-site/mojolearn_org/: go.html and go/mojolearn.html, served at /go and /go/mojolearn with no redirect by the
# Worker's static assets) and the tag is put into the built home page's <head>; the static host ignores ?go-get=1, so
# the page is the answer. Refuses to replace a page the mojolearn.org build already has, and checks all three.
go_import() {
  python3 -I - "$ML_WT/docs-site/mojolearn_org" "$ORG_WT/dist" <<'PY'
import pathlib, re, shutil, sys
src, dist = (pathlib.Path(a) for a in sys.argv[1:])
PAGES = ("go.html", "go/mojolearn.html")
TAG = re.compile(r'<meta name="go-import" content="[^"]*">')
tags = {rel: TAG.findall((src / rel).read_text(encoding="utf-8")) for rel in PAGES}
if any(len(t) != 1 for t in tags.values()) or len({t[0] for t in tags.values()}) != 1:
    sys.exit("go-import: %s must each hold one and the same go-import tag (%s)" % (", ".join(PAGES), tags))
meta = tags[PAGES[0]][0]
for rel in PAGES:
    if (dist / rel).exists():
        sys.exit("go-import: the mojolearn.org build already has %s; it would be replaced" % rel)
    (dist / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / rel, dist / rel)
index = dist / "index.html"
html = index.read_text(encoding="utf-8")
if TAG.search(html):
    sys.exit("go-import: the built home page already has a go-import tag; it must come from docs-site/mojolearn_org")
head = re.search(r"<head(\s[^>]*)?>", html, re.I)
if not head:
    sys.exit("go-import: no <head> in %s" % index)
index.write_text(html[:head.end()] + meta + html[head.end():], encoding="utf-8")
for rel in ("index.html",) + PAGES:
    text = (dist / rel).read_text(encoding="utf-8")
    body = re.search(r"<body[\s>]", text, re.I)
    found = TAG.findall(text)
    if found != [meta] or (body and text.index(meta) > body.start()):
        sys.exit("go-import: %s does not carry the tag once in its <head>" % rel)
print("go-import: %s on /, /go and /go/mojolearn" % meta)
PY
}
step go-import go_import

if [ "$DRY" = 1 ]; then
  echo "publish_sites: dry run done, nothing deployed. Outputs: $ML_WT/docs-site/_site and $ORG_WT/dist; record $LOGS/build.json"
  exit 0
fi

WRANGLER="$ORG_WT/node_modules/.bin/wrangler"
step deploy-docs bash -c "cd '$ML_WT/docs-site' && '$WRANGLER' deploy"
step deploy-site bash -c "cd '$ORG_WT' && '$WRANGLER' deploy"
grep -h -m 1 'Current Version ID' "$LOGS/deploy-docs.log" "$LOGS/deploy-site.log" | sed 's/^/   /' || true
echo "publish_sites: deployed mojolearn $VERSION (mojolearn $ML_SHA, mojolearn.org $ORG_SHA)."
echo "   https://docs.mojolearn.org/build.json and https://mojolearn.org/build.json carry the record; logs: $LOGS"
