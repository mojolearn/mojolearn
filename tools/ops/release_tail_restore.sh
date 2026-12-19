#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/release_tail_restore.sh -- THE RELEASE'S STATE ON A RUNNER (lane w506, 2026-12-19; tools/release_tool/tail.py,
# .github/workflows/release-tail.yml). Every stage of the tail starts with this: it puts the release's state and its
# files where the release tool looks for them, and proves each is the frozen one before any stage runs.
#
#   1. the candidate release is immutable and its SHA256SUMS has the sha256 the dispatch names (MANIFEST_SHA256)
#   2. the state archive (the draft release STATE_TAG, private) has the sha256 the dispatch names (STATE_SHA256); it is
#      unpacked under EVIDENCE (the tool's MOJOLEARN_EVIDENCE_ROOT); a path that leaves that directory refuses it
#   3. an earlier stage's state file (PREVIOUS_STATE, this run's artifact) replaces the archive's when it is of the same
#      commit and manifest: a rerun of a failed stage goes on from what the green stages recorded
#   4. the state's own manifest sha256 is MANIFEST_SHA256, and every file of the freeze manifest (state freeze_manifest:
#      each wheel, native archive and the formula, by sha256) is taken from the candidate release, hashed, and put at its
#      place under the release's directory. A file that is not the manifest's bytes stops here.
#
# Environment: GH_TOKEN, REPO (owner/name), VERSION, CANDIDATE_TAG, MANIFEST_SHA256, STATE_TAG, STATE_SHA256, EVIDENCE;
# PREVIOUS_STATE optional. No secret is read or printed. Serial by nature: one download of a few files and their
# hashes (the hashes run side by side, one file a thread); seconds on a runner.
set -euo pipefail
die() { echo "release_tail_restore: $*" >&2; exit 1; }
for name in GH_TOKEN REPO VERSION CANDIDATE_TAG MANIFEST_SHA256 STATE_TAG STATE_SHA256 EVIDENCE; do
    [ -n "${!name:-}" ] || die "$name is not set"
done
case "$CANDIDATE_TAG" in release-candidate-"$VERSION"-*) ;; *) die "the candidate tag $CANDIDATE_TAG is not release-candidate-$VERSION-<commit>" ;; esac
case "$STATE_TAG" in release-state-"$VERSION"-*) ;; *) die "the state tag $STATE_TAG is not release-state-$VERSION-<commit>" ;; esac
case "$MANIFEST_SHA256$STATE_SHA256" in *[!0-9a-f]*) die "a sha256 input is not hexadecimal" ;; esac
[ "${#MANIFEST_SHA256}" = 64 ] && [ "${#STATE_SHA256}" = 64 ] || die "a sha256 input is not 64 characters"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$EVIDENCE" "$work/state" "$work/candidate"

# 1. the candidate
immutable=$(gh api "repos/$REPO/releases/tags/$CANDIDATE_TAG" --jq .immutable)
[ "$immutable" = true ] || die "the candidate $CANDIDATE_TAG is not an immutable release"
gh release download "$CANDIDATE_TAG" --repo "$REPO" --dir "$work/candidate"
got=$(sha256sum "$work/candidate/SHA256SUMS" | cut -d' ' -f1)
[ "$got" = "$MANIFEST_SHA256" ] || die "the candidate's SHA256SUMS is $got, not the admitted $MANIFEST_SHA256"
# THE SEAL (tools/ops/release_seal.py): the seal file is the recorded one, every wheel and every evidence table of the
# candidate hashes to its line, and it says the release gate passed. This stage runs from the current tooling; the
# seal is its only proof of what it may publish.
[ -n "${SEAL_SHA256:-}" ] || die "SEAL_SHA256 is not set"
python3 "$(dirname "$0")/release_seal.py" check --dir "$work/candidate" --seal-sha256 "$SEAL_SHA256" \
    || die "the candidate is not the sealed one"

# 2. the state archive
gh release download "$STATE_TAG" --repo "$REPO" --pattern release-state.tar.gz --dir "$work/state"
got=$(sha256sum "$work/state/release-state.tar.gz" | cut -d' ' -f1)
[ "$got" = "$STATE_SHA256" ] || die "the state archive is $got, not the dispatched $STATE_SHA256"
tar -tzf "$work/state/release-state.tar.gz" > "$work/names.txt"
if grep -E '^/|(^|/)\.\.(/|$)' "$work/names.txt" > "$work/bad.txt"; then
    die "the state archive holds a path outside its directory: $(tr '\n' ' ' < "$work/bad.txt")"
fi
tar -xzf "$work/state/release-state.tar.gz" -C "$EVIDENCE" --no-same-owner

# 3 and 4. the state file, the manifest, the files
python3 - "$EVIDENCE" "$VERSION" "$MANIFEST_SHA256" "$work/candidate" "${PREVIOUS_STATE:-}" << 'PY'
import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

evidence, version, manifest, candidate, previous = sys.argv[1:6]
home = Path(evidence) / "release" / version
state_path = home / "capi-state.json"
state = json.loads(state_path.read_text())
if previous and Path(previous).is_file():
    earlier = json.loads(Path(previous).read_text())
    if earlier.get("commit") != state.get("commit") or earlier.get("manifest_sha256") != state.get("manifest_sha256"):
        sys.exit("release_tail_restore: the earlier stage's state is of another freeze (%s, %s)" % (
            str(earlier.get("commit"))[:12], str(earlier.get("manifest_sha256"))[:12]))
    shutil.copyfile(previous, state_path)
    state = earlier
    print("release_tail_restore: the state of the earlier stage is taken (%s)" % ", ".join(
        "%s %s" % (s, (state.get("steps") or {}).get(s, {}).get("status", "-"))
        for s in ("publish", "published", "crates", "record")))
if state.get("manifest_sha256") != manifest:
    sys.exit("release_tail_restore: the state's candidate manifest is %s, not the dispatched %s" % (
        str(state.get("manifest_sha256"))[:12], manifest[:12]))
sealed = state.get("freeze_manifest") or {}
files, paths = sealed.get("files") or {}, sealed.get("paths") or {}
if not files or set(files) != set(paths):
    sys.exit("release_tail_restore: the state holds no freeze manifest with a place for every file")
rel = home / str(state["commit"])[:12]


def digest(name):
    h = hashlib.sha256()
    with open(Path(candidate) / name, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return name, h.hexdigest()


missing = sorted(n for n in files if not (Path(candidate) / n).is_file())
if missing:
    sys.exit("release_tail_restore: the candidate release lacks %s" % ", ".join(missing[:6]))
with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(files), os.cpu_count() or 1))) as pool:
    got = dict(pool.map(digest, sorted(files)))
wrong = sorted(n for n in files if got[n] != files[n])
if wrong:
    sys.exit("release_tail_restore: not the frozen bytes: %s" % ", ".join(
        "%s is %s, the manifest's is %s" % (n, got[n][:12], files[n][:12]) for n in wrong[:6]))
for name, where in sorted(paths.items()):
    if os.path.isabs(where) or ".." in Path(where).parts:
        sys.exit("release_tail_restore: the manifest places %s outside the release's directory (%s)" % (name, where))
    dest = rel / where
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(candidate) / name, dest)
# the candidate's own sums at the release's directory, and beside each directory of wheels or native archives a sums
# file of the manifest's hashes where the archive brought none (the Julia generator and the install checks read one)
shutil.copyfile(Path(candidate) / "SHA256SUMS", rel / "SHA256SUMS")
by_dir = {}
for name, where in paths.items():
    by_dir.setdefault((rel / where).parent, []).append(name)
for folder, names in sorted(by_dir.items()):
    sums = folder / ("NATIVE-SHA256SUMS" if folder.parent.name == "native" else "SHA256SUMS")
    if folder.parent.name in ("native", "dist") and not sums.is_file():
        sums.write_text("".join("%s  %s\n" % (files[n], n) for n in sorted(names)))
if os.environ.get("GITHUB_ENV"):
    with open(os.environ["GITHUB_ENV"], "a") as fh:
        fh.write("RELEASE_DIR=%s\n" % rel)
        # the commit that holds the R and Julia records of the sealed archives (the tags are on it)
        fh.write("RECORDS_COMMIT=%s\n" % ((state.get("records") or {}).get("commit") or ""))
print("release_tail_restore: %s %s restored under %s: %d files are the manifest's bytes (manifest %s)" % (
    version, str(state["commit"])[:12], rel, len(files), str(sealed.get("sha256"))[:12]))
PY
