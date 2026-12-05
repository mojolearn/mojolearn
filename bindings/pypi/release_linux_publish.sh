#!/usr/bin/env bash
# Publish a packed, audited Linux wheel through the Trusted Publisher route:
# manifest, GitHub release, workflow dispatch, watch. One command.
#
#   bash bindings/pypi/release_linux_publish.sh <final .whl> <tag> <none|testpypi|pypi> <workdir> --light-smoke <results.json>
#   bash bindings/pypi/release_linux_publish.sh <final .whl> <tag> <none|testpypi|pypi> <workdir> --full
#   bash bindings/pypi/release_linux_publish.sh <final .whl> <tag> <none|testpypi|pypi> <workdir> --preverified
#
# THE LIGHT ROUTE IS THE DEFAULT. --light-smoke takes the
# tools/qualify_verifier_wheel.py --scope expanded receipt for the exact Linux
# or macOS wheel, stages and checks it, and selects the bounded light workflow
# for that one platform. The full native Linux certification route is opt-in
# with --full. With neither, the script refuses: until 0.8.12 an omitted flag
# silently chose the full route.
# Every route requires MOJOLEARN_REQUIREMENTS_LEDGER. The source-bound canonical
# pre gate and exact artifact hashes are validated locally and again in CI from
# private R2 evidence. --preverified retains the legacy artifact-format marker;
# that marker supplies no qualification and cannot bypass the ledger gate.
# MOJOLEARN_ARTIFACT_SOURCE_COMMIT optionally pins an older frozen artifact
# source when only pack/publish tools changed; defaults to HEAD. The release
# tag still names the current tools, while the wheel and receipt keep their
# original source witness.
#
# Optional installed qualification (run it when numerics changed or the
# release is paper evidence; docs/RELEASE_CHECKLIST.md step 4):
#
#   MOJOLEARN_QUAL_SM89=<sm_89 release-build dir> MOJOLEARN_QUAL_SM90A=<sm_90a release-build dir> \
#   MOJOLEARN_QUAL_GFX942=<gfx942 release-build dir> MOJOLEARN_QUAL_PROOFS=<dir with cuda-sm_89.json cuda-sm_90a.json hip-gfx942.json> \
#   bash bindings/pypi/release_linux_publish.sh ...
#
# With those set, the three columns are staged, the admission checker runs,
# and the archive is attached to the release and bound in the manifest.
# Without them the manifest carries the wheel alone and the workflow's
# verifier checks payload, RECORD, metadata and hashes only.
#
# <tag> is created at HEAD if it does not exist. The workflow checks out that
# tag, so HEAD must be the commit the wheel was built from or one whose
# native inventory is unchanged. The inventory (native_inventory in
# tools/check_linux_release_qualification.py) is every .mojo file, the .py
# and .sh files under bindings/, bindings/linux/ and bindings/mojolearn/,
# pixi.toml, pixi.lock and tools/linux_surface_qualification.sh. Docs,
# other tools/*.sh and tools/*.py do not count; tools/*.py join the
# qualification-sources set only when installed qualification is attached.
# Create the tag explicitly at the build commit when main has moved on.
set -euo pipefail
# Every route, including GitHub-only publish=none, uses the canonical ledger.
# The private bundle is verified again in CI; legacy manifest fields alone do
# not authorize publication or waive any requirement.
# MOJOLEARN_ADMITTED_FACTS (tools/release.py --identity-on-wheels, 2026-11-07): identity-admit is the one check of a
# release; the publisher binds the facts it admitted (version, frozen commit, admission commit, table sha256, wheel
# sha256s) and requires this wheel's sha256 among them. Nothing re-derives the requirements ledger then.
if [ -z "${MOJOLEARN_ADMITTED_FACTS:-}" ]; then
  : "${MOJOLEARN_REQUIREMENTS_LEDGER:?set MOJOLEARN_REQUIREMENTS_LEDGER to the canonical release requirements.json}"
fi
WHL=$(cd "$(dirname "${1:?final wheel}")" && pwd)/$(basename "$1")
TAG="${2:?tag, e.g. alpha-api-0.7.0-20260909}"
PUBLISH="${3:?none|testpypi|pypi}"
WORK="${4:?workdir}"
case "$PUBLISH" in none|testpypi|pypi) ;; *) echo "publish must be none, testpypi or pypi" >&2; exit 2 ;; esac
case "$TAG" in alpha-api-*) ;; *) echo "the workflow's alpha route requires an alpha-api-* tag" >&2; exit 2 ;; esac
LIGHT_SMOKE=""; VALIDATION_PROFILE=light; LIGHT_PLATFORM=linux; PREVERIFIED=""
case "${5:-}" in
  --light-smoke)
    [ "$#" -eq 6 ] || { echo "expected --light-smoke <results.json>" >&2; exit 2; }
    LIGHT_SMOKE=$(cd "$(dirname "$6")" && pwd)/$(basename "$6")
    [ -f "$LIGHT_SMOKE" ] || { echo "missing smoke receipt: $LIGHT_SMOKE" >&2; exit 2; } ;;
  --full)
    [ "$#" -eq 5 ] || { echo "--full takes no argument" >&2; exit 2; }
    VALIDATION_PROFILE=full ;;
  --preverified)
    [ "$#" -eq 5 ] || { echo "--preverified takes no argument" >&2; exit 2; }
    [ -z "${MOJOLEARN_QUAL_SM89:-}" ] || { echo "--preverified attaches no installed qualification; unset MOJOLEARN_QUAL_SM89" >&2; exit 2; }
    VALIDATION_PROFILE=preverified; PREVERIFIED=1 ;;
  "")
    echo "REFUSING: the light route is the default and needs --light-smoke <results.json>; pass --full for full certification or --preverified for retained evidence. Every route also requires the canonical release ledger." >&2
    exit 2 ;;
  *) echo "expected --light-smoke <results.json>, --full or --preverified" >&2; exit 2 ;;
esac
# A manylinux wheel is one package of the split set: the core mojolearn_core-*,
# the plugins mojolearn_nvidia-* / mojolearn_amd-*, or the file-free mojolearn-*.
case "$WHL" in
  *manylinux*) ;;
  *macosx*)
    [ -n "$LIGHT_SMOKE$PREVERIFIED" ] || { echo "macOS publication requires --light-smoke or --preverified" >&2; exit 2; }
    LIGHT_PLATFORM=macos ;;
  *) echo "REFUSING: $WHL is neither a repaired manylinux wheel nor a macOS wheel" >&2; exit 2 ;;
esac
# this script lives in bindings/pypi/ (the Python adapter, lane RELSPLIT); the repository is two levels up
REPO="${MOJOLEARN_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO"
HEAD_SHA=$(git rev-parse HEAD)
ARTIFACT_SOURCE_COMMIT="${MOJOLEARN_ARTIFACT_SOURCE_COMMIT:-$HEAD_SHA}"
[[ "$ARTIFACT_SOURCE_COMMIT" =~ ^[0-9a-f]{40}$ ]] || {
  echo "MOJOLEARN_ARTIFACT_SOURCE_COMMIT must be a full lowercase commit SHA" >&2; exit 2;
}
mkdir -p "$WORK"; WORK=$(cd "$WORK" && pwd)
ART="$WORK/artifact"; rm -rf "$ART"; mkdir -p "$ART"; cp "$WHL" "$ART/"
WSHA=$(shasum -a 256 "$WHL" | cut -d' ' -f1)
# The retained producer bytes are uploaded only to private R2. No raw
# ledger/evidence is attached to the public GitHub release.
BUNDLE="$WORK/requirements-admission.tar.gz"
ADMISSION="$WORK/requirements-admission.json"
# Every package of one release shares the frozen dependency analyses (keyed by analyzer, revision and
# request): the first bundle runs them in parallel (MOJOLEARN_ADMISSION_JOBS, default all cores; or on
# MOJOLEARN_ADMISSION_WORKER=<ssh target>), the others reuse them. 0.8.65 reran all ten, serially, per package.
DEPENDENCY_CACHE="${MOJOLEARN_DEPENDENCY_CACHE:-$(dirname "$WORK")/dependency-logs}"
if [ -n "${MOJOLEARN_ADMITTED_FACTS:-}" ]; then
  # the admitted facts are the admission: this wheel must be one identity-admit admitted, from this source
  python3 - "$MOJOLEARN_ADMITTED_FACTS" "$WSHA" "$ARTIFACT_SOURCE_COMMIT" "$ADMISSION" <<'EOF'
import json, sys
facts = json.load(open(sys.argv[1]))
if facts.get("source_commit") != sys.argv[3]:
    sys.exit("REFUSING: the admitted facts are of source %s, not %s" % (facts.get("source_commit"), sys.argv[3]))
if sys.argv[2] not in (facts.get("wheels") or {}).values():
    sys.exit("REFUSING: sha256 %s is not a wheel identity-admit admitted (%s)" % (sys.argv[2], sys.argv[1]))
json.dump(dict(facts, admission="admitted by identity-admit at %s" % facts.get("admitted_commit")),
          open(sys.argv[4], "w"), indent=1, sort_keys=True)
EOF
  tar -czf "$BUNDLE" -C "$(dirname "$ADMISSION")" "$(basename "$ADMISSION")"
else
python3 tools/release_publish_admission.py bundle --ledger "$MOJOLEARN_REQUIREMENTS_LEDGER" \
  --root "$REPO" --source "$ARTIFACT_SOURCE_COMMIT" --wheel "$ART/$(basename "$WHL")" \
  --output "$BUNDLE" --dependency-cache "$DEPENDENCY_CACHE" --upload > "$ADMISSION"
fi
VERSION=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["version"])' "$ADMISSION")
BUNDLE_SHA=$(shasum -a 256 "$BUNDLE" | cut -d' ' -f1)

LIGHT_ASSET=""; LSHA=""
if [ -n "$LIGHT_SMOKE" ]; then
  LIGHT_ASSET="$ART/light-smoke-$LIGHT_PLATFORM.json"
  cp "$LIGHT_SMOKE" "$LIGHT_ASSET"
  LSHA=$(shasum -a 256 "$LIGHT_ASSET" | cut -d' ' -f1)
fi

TAR=""; TSHA=""
if [ -n "${MOJOLEARN_QUAL_SM89:-}" ]; then
  echo "== stage the three columns and run the admission check =="
  Q="$WORK/qualification"; rm -rf "$Q"; mkdir -p "$Q/build-proofs" "$Q/cuda" "$Q/hip"
  cp "$MOJOLEARN_QUAL_PROOFS"/cuda-sm_89.json "$MOJOLEARN_QUAL_PROOFS"/cuda-sm_90a.json "$MOJOLEARN_QUAL_PROOFS"/hip-gfx942.json "$Q/build-proofs/"
  stage() { rsync -a --exclude venv --exclude tools-venv --exclude '*.whl' --exclude '.DS_Store' "$1/" "$2/"; }
  stage "$MOJOLEARN_QUAL_SM89" "$Q/cuda/sm_89"
  stage "$MOJOLEARN_QUAL_SM90A" "$Q/cuda/sm_90a"
  stage "$MOJOLEARN_QUAL_GFX942" "$Q/hip/gfx942"
  python3 tools/check_linux_release_qualification.py "$WHL" --qualification-root "$Q" \
    --source-root "$REPO" --profile release-linux3 | tee "$WORK/admission.json"
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$WORK/admission.json')).get('status')=='PASSED' else 1)" \
    || { echo "ADMISSION FAILED; read $WORK/admission.json"; exit 1; }
  TAR="$WORK/linux-qualification.tar.gz"
  COPYFILE_DISABLE=1 tar -C "$Q" -czf "$TAR" --no-xattrs build-proofs cuda hip
  TSHA=$(shasum -a 256 "$TAR" | cut -d' ' -f1)
fi

echo "== manifest =="
python3 - "$ART/alpha-manifest.json" "$VERSION" "$(basename "$WHL")" "$WSHA" "$TSHA" "$ARTIFACT_SOURCE_COMMIT" "$LSHA" "$(basename "$LIGHT_ASSET")" "$PREVERIFIED" "$BUNDLE_SHA" <<'EOF'
import json, sys
out, version, wheel, wsha, tsha, source, smoke_sha, smoke_name, preverified, bundle_sha = sys.argv[1:]
doc = {"schema": "mojolearn.alpha-release.v1", "version": version, "release_profile": "alpha-api",
       "files": {wheel: wsha}, "requirements_admission": {"bundle_sha256": bundle_sha, "source_commit": source}}
if smoke_sha:
    doc["light_smoke"] = {"source_commit": source, "receipts": {smoke_name: smoke_sha}}
if preverified:
    # Legacy artifact-format metadata only; never publication authorization.
    # The canonical ledger bundle above and CI guard supply actual qualification.
    doc["qualification_reuse"] = {"source_commit": source, "basis": "completed checks on merged main",
                                  "new_runtime_verification": False}
if tsha:
    doc["linux_qualification"] = {"file": "linux-qualification.tar.gz", "sha256": tsha, "wheel": wheel}
# tools/release.py (2026-10-08, releases rent nothing): a native set with no installed smoke is named,
# e.g. {"sm_90a": "not run (no Hopper box held)"}; it publishes on its GitHub build receipt
import os
notes = json.loads(os.environ.get("MOJOLEARN_ALPHA_SMOKE_NOTES") or "{}")
if notes and not preverified:
    doc["smoke"] = {str(k): str(v) for k, v in sorted(notes.items())}
open(out, "w").write(json.dumps(doc, indent=2, sort_keys=True) + "\n")
EOF
MSHA=$(shasum -a 256 "$ART/alpha-manifest.json" | cut -d' ' -f1)
if [ -n "$TAR" ]; then
  python3 bindings/verify_alpha_artifacts.py "$ART" --manifest-sha256 "$MSHA" --qualification-archive "$TAR" --source-root "$REPO" | tee "$WORK/file-admission.json"
elif [ -n "$PREVERIFIED" ]; then
  python3 bindings/verify_alpha_artifacts.py "$ART" --manifest-sha256 "$MSHA" --preverified-source "$ARTIFACT_SOURCE_COMMIT" | tee "$WORK/file-admission.json"
else
  python3 bindings/verify_alpha_artifacts.py "$ART" --manifest-sha256 "$MSHA" | tee "$WORK/file-admission.json"
fi

if [ -n "$LIGHT_ASSET" ]; then
  python3 tools/check_light_release.py "$ART" --source-commit "$ARTIFACT_SOURCE_COMMIT" --platform "$LIGHT_PLATFORM"
fi

echo "== GitHub release $TAG =="
git rev-parse -q --verify "refs/tags/$TAG" >/dev/null || { git tag -a "$TAG" -m "mojolearn $VERSION $LIGHT_PLATFORM wheel" "$HEAD_SHA"; git push origin "refs/tags/$TAG"; }
# Check the exact staged bytes again immediately before any public upload.
if [ -n "${MOJOLEARN_ADMITTED_FACTS:-}" ]; then
  [ "$(shasum -a 256 "$ART/$(basename "$WHL")" | cut -d' ' -f1)" = "$WSHA" ] \
    || { echo "REFUSING: the staged wheel changed after admission" >&2; exit 1; }
else
python3 tools/release_publish_admission.py wheels --bundle "$BUNDLE" --bundle-sha256 "$BUNDLE_SHA" \
  --ledger "$MOJOLEARN_REQUIREMENTS_LEDGER" --source "$ARTIFACT_SOURCE_COMMIT" --wheel "$ART/$(basename "$WHL")"
fi
if ! gh release view "$TAG" >/dev/null 2>&1; then
  NOTES="Linux x86-64 wheel with CUDA sm_89, CUDA sm_90a and HIP gfx942 sets in fast and identical modes, built from $ARTIFACT_SOURCE_COMMIT; packaging/publishing tools at $HEAD_SHA. See CHANGELOG.md."
  [ -n "$TAR" ] && NOTES="$NOTES linux-qualification.tar.gz is the install-and-test record on each architecture." \
                || NOTES="$NOTES Installed per-architecture qualification was not run for this release."
  # THE SPLIT LINUX PACKAGES (bindings/mojolearn/gpu_plugins.py): one package per release.
  case "$(basename "$WHL")" in
    mojolearn_nvidia-*) NOTES="mojolearn-nvidia: the NVIDIA (CUDA) sets (native sm_89 and PTX sm_80) of mojolearn $VERSION for Linux x86-64; pip install mojolearn-nvidia installs it with mojolearn-core (published after the core); built from $ARTIFACT_SOURCE_COMMIT; packaging/publishing tools at $HEAD_SHA. See CHANGELOG.md." ;;
    mojolearn_amd-*) NOTES="mojolearn-amd: the AMD (ROCm/HIP) sets of mojolearn $VERSION for Linux x86-64; pip install mojolearn-amd installs it with mojolearn-core $VERSION (published after the core); built from $ARTIFACT_SOURCE_COMMIT; packaging/publishing tools at $HEAD_SHA. See CHANGELOG.md." ;;
    mojolearn_core-*) NOTES="mojolearn-core $VERSION: the Linux x86-64 core (Python, host bindings, MAX runtime) with no vendor dependency; mojolearn-nvidia and mojolearn-amd $VERSION each require it, and pip install mojolearn installs all of them; built from $ARTIFACT_SOURCE_COMMIT; packaging/publishing tools at $HEAD_SHA. See CHANGELOG.md." ;;
    mojolearn-*manylinux*) NOTES="mojolearn $VERSION for Linux x86-64: a file-free wheel requiring mojolearn-core, mojolearn-nvidia and mojolearn-amd $VERSION (published last), so pip install mojolearn installs everything; packaging/publishing tools at $HEAD_SHA. See CHANGELOG.md." ;;
  esac
  [ "$LIGHT_PLATFORM" != macos ] || NOTES="macOS arm64 wheel built from $ARTIFACT_SOURCE_COMMIT; packaging/publishing tools at $HEAD_SHA. See CHANGELOG.md."
  [ -z "$LIGHT_ASSET" ] || NOTES="$NOTES Exact installed wheel passed the expanded smoke; its receipt is attached."
  [ -z "$PREVERIFIED" ] || NOTES="$NOTES Publication requires the canonical release ledger and its private source-bound evidence bundle; CI independently revalidates that ledger and these exact wheel bytes."
  [ -z "${MOJOLEARN_ALPHA_SMOKE_NOTES:-}" ] || NOTES="$NOTES Installed smoke per native set: $MOJOLEARN_ALPHA_SMOKE_NOTES (alpha-manifest.json smoke)."
  # shellcheck disable=SC2086
  gh release create "$TAG" --latest --target "$HEAD_SHA" --title "$(basename "$WHL" | cut -d- -f1 | tr _ -) $VERSION $LIGHT_PLATFORM" --notes "$NOTES" \
    "$ART/$(basename "$WHL")" "$ART/alpha-manifest.json" ${TAR:+"$TAR"} ${LIGHT_ASSET:+"$LIGHT_ASSET"}
else
  # A rerun after a failed upload (0.8.55: the first macOS wheel was over PyPI's limit) finds the candidate release
  # already made: replace its assets with this attempt's, or the workflow downloads the old wheel and manifest and
  # stops on "Manifest hash/bound mismatch". PyPI never accepts a second copy of a published file, so this only
  # ever replaces an unpublished candidate.
  # shellcheck disable=SC2086
  gh release upload "$TAG" --clobber \
    "$ART/$(basename "$WHL")" "$ART/alpha-manifest.json" ${TAR:+"$TAR"} ${LIGHT_ASSET:+"$LIGHT_ASSET"}
fi

echo "== dispatch release-provenance.yml publish=$PUBLISH =="
# Choose explicitly: old calls keep full certification, receipts use bounded admission.
DISPATCHED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
gh workflow run release-provenance.yml --ref "$TAG" -f validation_profile="$VALIDATION_PROFILE" -f light_platform="$LIGHT_PLATFORM" -f artifact_source_commit="$ARTIFACT_SOURCE_COMMIT" -f publish="$PUBLISH" -f alpha_candidate_tag="$TAG" -f alpha_manifest_sha256="$MSHA" -f requirements_bundle_sha256="$BUNDLE_SHA" ${MOJOLEARN_OWNER_WAIVER:+-f owner_waiver_sha256="$(shasum -a 256 "$MOJOLEARN_OWNER_WAIVER" | cut -d" " -f1)"}
sleep 20
RUN=$(gh run list --workflow release-provenance.yml --branch "$TAG" --event workflow_dispatch \
  --created ">=$DISPATCHED_AT" --limit 1 --json databaseId --jq '.[0].databaseId')
[[ "$RUN" =~ ^[0-9]+$ ]] || { echo "No new workflow run found for $TAG; inspect the dispatch before retrying" >&2; exit 1; }
echo "run $RUN"
gh run watch "$RUN" --exit-status || { echo "WORKFLOW FAILED run=$RUN"; exit 1; }
echo "DONE publish=$PUBLISH tag=$TAG wheel_sha256=$WSHA manifest_sha256=$MSHA run=$RUN"
