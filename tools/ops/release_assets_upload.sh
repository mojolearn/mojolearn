#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/release_assets_upload.sh -- the body of .github/workflows/release-assets.yml (lane w506, 2026-12-18): a
# release's large assets are put on its GitHub release FROM WHERE THEY ALREADY ARE, by a GitHub runner, never through
# the release laptop.
#
# Why: the 0.9.1 release stalled on one upload. The candidate's 1.4 GB (four Linux wheels, the native archives, the
# macOS wheel) went from the laptop at about 150 KB/s on an airport network, two and a half hours, while both rented
# GPU machines waited. The Linux files were built on the CPU box and were already in R2 with their sha256.
#
#   env ASSETS_TAG        the release (a draft the release tool made) the assets go to
#       ASSETS_WANTED     lines `<sha256>  <asset name>`: exactly the files to put, each by the sha256 the release tool
#                         pinned (the sums of what it verified); nothing else is uploaded
#       ASSETS_FROM_TAG   optional: another release of this repository to copy an asset from (the gate-linux release for
#                         the gate-inputs one, the gate-inputs release for the release candidate)
#       ASSETS_BUNDLE     optional: lines `<sha256>  <presigned GET URL>` of the pieces of the Linux build job's results
#                         bundle in R2, in order (tools/box_persist.py bundle_urls: each URL reads one object and expires
#                         in two hours); the bundle is a tar.gz stream cut in pieces
#       GH_TOKEN          the workflow's own token (contents: write), for `gh`
#       GITHUB_REPOSITORY owner/name
#
# Every file is checked against ITS sha256 before it is uploaded: a piece of the bundle against its line, then each
# wanted file against the sha256 the release tool pinned, whichever source it came from. A wanted file that no source
# holds with those bytes makes the job red and uploads nothing more. An asset the release already holds is left alone
# (the release tool compares every asset's digest with its own sums before it seals the release, and the GPU gates and
# admit check the sha256 of what they download: who uploaded a file changes nothing of what is verified). No URL is
# printed: the workflow masks them and this script echoes none.
#
# Parallel plan: the pieces download side by side (curl), the bundle's files are hashed side by side (xargs -P nproc),
# the uploads run four at a time (gh, one process a file). A free two-core runner: seconds of CPU, the time is network.
set -u -o pipefail
TAG=${ASSETS_TAG:?ASSETS_TAG (the release tag)}
WANTED=${ASSETS_WANTED:?ASSETS_WANTED (lines: sha256, two spaces, asset name)}
REPO=${GITHUB_REPOSITORY:?GITHUB_REPOSITORY}
FROM_TAG=${ASSETS_FROM_TAG:-}
BUNDLE=${ASSETS_BUNDLE:-}
WORK=${RUNNER_TEMP:-/tmp}/release-assets
rm -rf "$WORK"; mkdir -p "$WORK/pieces" "$WORK/bundle" "$WORK/out" "$WORK/from"
say() { echo "[$(date -u +%H:%M:%S) release-assets] $*"; }
die() { say "REFUSING: $*"; exit 1; }

printf '%s\n' "$WANTED" | grep -v '^[[:space:]]*$' > "$WORK/wanted.txt" || true
[ -s "$WORK/wanted.txt" ] || die "ASSETS_WANTED names no file"
while read -r sha name; do
    [[ "$sha" =~ ^[0-9a-f]{64}$ ]] || die "a wanted line has no sha256: '$sha'"
    [[ "$name" =~ ^[A-Za-z0-9._+-]+$ ]] || die "a wanted asset name has other characters than a file name's: '$name'"
done < "$WORK/wanted.txt"
[ "$(cut -d' ' -f3- "$WORK/wanted.txt" | sort | uniq -d | wc -l)" = 0 ] || die "a wanted asset name is listed twice"

# what the release already holds: never uploaded again
gh release view "$TAG" --repo "$REPO" --json assets --jq '.assets[].name' > "$WORK/have.txt" 2> "$WORK/view.err" \
    || die "the release $TAG cannot be read ($(head -c 200 "$WORK/view.err"))"

# ---- source 1: the Linux build job's results bundle in R2
if [ -n "$BUNDLE" ]; then
    printf '%s\n' "$BUNDLE" | grep -v '^[[:space:]]*$' > "$WORK/bundle.txt"
    n=0
    while read -r sha url; do
        [[ "$sha" =~ ^[0-9a-f]{64}$ ]] || die "a bundle line has no sha256"
        printf '%s\n' "$url" > "$WORK/pieces/$(printf '%03d' "$n").url"
        printf '%s\n' "$sha" > "$WORK/pieces/$(printf '%03d' "$n").sha"
        n=$((n + 1))
    done < "$WORK/bundle.txt"
    say "the results bundle: $n pieces"
    pids=()
    for u in "$WORK"/pieces/*.url; do
        ( curl -fsSL --retry 5 --retry-delay 5 -o "${u%.url}.part" "$(cat "$u")" ) 2> "${u%.url}.err" &
        pids+=("$!")
    done
    bad=0
    for p in "${pids[@]}"; do wait "$p" || bad=1; done
    [ "$bad" = 0 ] || die "a piece of the results bundle did not download (the links expire two hours after the release tool made them: run the step again)"
    for s in "$WORK"/pieces/*.sha; do
        got=$(sha256sum "${s%.sha}.part" | cut -d' ' -f1)
        [ "$got" = "$(cat "$s")" ] || die "piece $(basename "${s%.sha}") of the results bundle is ${got:0:12}, not the $(cut -c1-12 "$s") its manifest names"
    done
    cat "$WORK"/pieces/*.part | tar -xzf - -C "$WORK/bundle" || die "the results bundle did not unpack"
    rm -f "$WORK"/pieces/*.part
    # every file of the bundle by its sha256 (side by side)
    ( cd "$WORK/bundle" && find . -type f -size +0 -print0 | xargs -0 -P "$(nproc)" -n 16 sha256sum ) > "$WORK/bundle.sha" \
        || die "the bundle's files could not be hashed"
    say "the results bundle: $(wc -l < "$WORK/bundle.sha") files"
fi

# ---- each wanted file, from the bundle or from the other release, by its pinned sha256
missing=0
while read -r sha name; do
    if grep -qxF "$name" "$WORK/have.txt"; then
        say "$name: the release holds it already"
        continue
    fi
    src=""
    if [ -s "$WORK/bundle.sha" ]; then
        src=$(awk -v s="$sha" '$1 == s {sub(/^[0-9a-f]+  /, ""); print; exit}' "$WORK/bundle.sha")
        [ -z "$src" ] || src="$WORK/bundle/$src"
    fi
    if [ -z "$src" ] && [ -n "$FROM_TAG" ]; then
        if gh release download "$FROM_TAG" --repo "$REPO" --pattern "$name" --dir "$WORK/from" > /dev/null 2>&1 \
                && [ -f "$WORK/from/$name" ]; then
            src="$WORK/from/$name"
        fi
    fi
    if [ -z "$src" ] || [ ! -f "$src" ]; then
        say "MISSING $name: no source holds a file of sha256 ${sha:0:12}"
        missing=1
        continue
    fi
    got=$(sha256sum "$src" | cut -d' ' -f1)
    if [ "$got" != "$sha" ]; then
        say "MISMATCH $name: the source's file is ${got:0:12}, not the pinned ${sha:0:12}"
        missing=1
        continue
    fi
    cp "$src" "$WORK/out/$name"
done < "$WORK/wanted.txt"
[ "$missing" = 0 ] || die "a wanted file is missing or is not the pinned bytes: nothing is uploaded"

# ---- the uploads, four at a time, each file its own process (a failed one is named; a rerun skips what landed)
count=$(find "$WORK/out" -type f | wc -l | tr -d ' ')
if [ "$count" = 0 ]; then say "nothing to upload: the release holds every wanted file"; exit 0; fi
say "uploading $count files ($(du -sh "$WORK/out" | cut -f1)) to $TAG"
find "$WORK/out" -type f -print0 | xargs -0 -P 4 -n 1 sh -c \
    'gh release upload "$0" "$2" --repo "$1" > /dev/null 2>&1 && echo "uploaded $(basename "$2")" || { echo "FAILED $(basename "$2")"; exit 1; }' \
    "$TAG" "$REPO" | tee "$WORK/uploads.txt"
if grep -q '^FAILED ' "$WORK/uploads.txt" || [ "$(grep -c '^uploaded ' "$WORK/uploads.txt")" != "$count" ]; then
    die "an upload failed ($(grep -c '^uploaded ' "$WORK/uploads.txt") of $count landed): run the workflow again, it skips what the release holds"
fi
say "done: $count files on $TAG"
