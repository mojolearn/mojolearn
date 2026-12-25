# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/once_packages.sh -- sourced (bash 3.2 or later, Linux and the Mac), never run. THE COMMIT'S PACKAGES AND THE
# COMMIT'S TREE for the two one-time tests' box jobs (tools/ops/cross_language_once_job.sh,
# tools/ops/cross_vendor_once_job.sh), written once. The caller defines `say` and `sha256sum` (shasum on the Mac).
#
#   once_url_of_commit <url> <commit>
#       0 when the download base of a candidate (.../release-candidate-<version>-<commit12>) or of the gates' inputs
#       (.../gate-linux-<version>-<commit12>, the Linux packages alone, staged first; .../gate-inputs-...) names <commit>; 1, said, when it
#       names another. A base whose tag names no commit (v<version>) passes here and is judged by once_headers alone
#   once_download <url> <sums file name> <wheel tag word> <dir>
#       this platform's files of one sums file (SHA256SUMS or NATIVE-SHA256SUMS) of a GitHub release into <dir>, every
#       file at once, each checked against its line; <dir>/<sums file name> then holds this platform's lines only.
#       1, said, when the sums file is absent, names no file of this platform, or a file did not arrive whole
#   once_headers <unpacked core archive> <tree>
#       0 when the archive's three C headers are the tree's byte for byte: a package of another commit's interface is
#       refused before anything runs on it
#   once_tree_at <tree> <commit>
#       HEAD, the index and every tracked file of <tree> are <commit>. The NVIDIA pod's tree is a patch sync (tools/dev_pod.sh:
#       HEAD is the merge base with main, the lane's files lie over it), so `git archive HEAD`, by which the Go, Rust and
#       Lean install units take their package, would pack the merge base's adapters: the commit is fetched (it is pushed)
#       and HEAD and the index are moved to it, no file touched. A tracked file that then differs from the commit is
#       refused, named: what runs is the commit, or nothing does. The next sync resets the tree to its own base

once_url_of_commit() {
    local tag=${1%/} got
    tag=${tag##*/}
    case "$tag" in
        release-candidate-*|gate-linux-*|gate-inputs-*)
            got=${tag##*-}
            [ "$got" = "$(printf '%s' "$2" | cut -c1-${#got})" ] && [ "${#got}" -ge 7 ] && return 0
            say "the release $tag holds the packages of commit $got, not of $(printf '%s' "$2" | cut -c1-12)"
            return 1 ;;
    esac
    return 0
}

once_download() {
    local url=${1%/} sums=$2 tag=$3 dir=$4 name _sum
    rm -rf "$dir" && mkdir -p "$dir" || { say "cannot make $dir"; return 1; }
    curl -fsSL --retry 3 -o "$dir/all.sums" "$url/$sums" || { say "the release $url has no $sums"; return 1; }
    grep "$tag" "$dir/all.sums" > "$dir/$sums" || { say "$sums of $url names no $tag file"; return 1; }
    rm -f "$dir/all.sums"
    while read -r _sum name; do
        [ -n "$name" ] || continue
        curl -fsSL --retry 3 -o "$dir/${name#\*}" "$url/${name#\*}" > /dev/null 2>&1 &
    done < "$dir/$sums"
    wait
    ( cd "$dir" && sha256sum -c "$sums" ) > "$dir/check.log" 2>&1 && return 0
    say "of $url, not downloaded whole: $(grep -v ': OK$' "$dir/check.log" | head -n 5 | tr '\n' ' ')"
    return 1
}

once_headers() {
    local h
    for h in mojolearn_core.h mojolearn_estimators.h mojolearn_functions.h; do
        cmp -s "$1/include/$h" "$2/src/capi/$h" \
            || { say "the core archive's include/$h is not this commit's src/capi/$h: the packages are another commit's"; return 1; }
    done
}

once_tree_at() {
    local differ
    if [ "$(git -C "$1" rev-parse HEAD 2> /dev/null)" != "$2" ]; then
        git -C "$1" cat-file -e "$2^{commit}" 2> /dev/null || git -C "$1" fetch -q --depth=1 origin "$2" \
            || { say "the commit $2 did not fetch from the tree's origin (it must be pushed)"; return 1; }
        git -C "$1" reset -q --mixed "$2" > /dev/null 2>&1
        [ "$(git -C "$1" rev-parse HEAD 2> /dev/null)" = "$2" ] || { say "HEAD of $1 did not move to $2"; return 1; }
    fi
    differ=$(git -C "$1" status --porcelain --untracked-files=no 2> /dev/null | head -n 5 | tr '\n' ' ')
    [ -z "$differ" ] || { say "tracked files of $1 are not commit $(printf '%s' "$2" | cut -c1-12)'s: $differ"; return 1; }
}
