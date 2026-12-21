#!/bin/sh
# tools/dataset_store.sh -- the pinned datasets and corpora, held once in
# Cloudflare R2 instead of refetched per box.
#
# WHY THIS EXISTS. Every rented box used to rebuild Istella-S from
# library.istella.it: about 6 minutes for the 472 MB tarball on a good day
# (40+ on a bad one, and one run blew a 2400 s timeout at 464 of 472 MB) and
# then about 18 minutes to decode it into the 2.25 GB npz. On 2026-09-12 a
# GBDT leg spent 21 minutes on setup to produce 4.5 minutes of measurement.
# R2 stores about 2.9 GB for pennies a month and charges NO egress, so a pod
# pulls a pre-decoded npz at datacenter speed and the decode never happens
# again.
#
# WHAT IT DOES NOT DO. It edits no pinned artifact. `speed_gbdt_arm.py`
# already returns early when its npz exists, and tools/fetch_corpus_*.sh
# already honour MOJOLEARN_CORPUS_SOURCE_DIR, so this script only has to put
# bytes where that code already looks. The corpus fetchers keep verifying
# their own sha256/md5/length pins; nothing here replaces a check.
#
# CREDENTIALS NEVER REACH A RENTED BOX. `presign` mints a short-lived URL on
# this machine; the box receives only that URL and fetches it with plain
# resumable curl. The secret stays in ~/.mojolearn_r2, is never passed in
# argv and is never printed.
#
#   sh tools/dataset_store.sh stage "<ssh flags+target>" <key>...
#                                                   # THE ONE A LEG CALLS: put
#                                                   # keys on a rented box,
#                                                   # verified, no credential
#                                                   # leaving this machine
#   sh tools/dataset_store.sh manifest              # hash local files, write the pins
#   sh tools/dataset_store.sh push [key...]         # upload (default: all)
#   sh tools/dataset_store.sh list
#   sh tools/dataset_store.sh presign <key> [secs]  # GET URL to hand to a box
#   sh tools/dataset_store.sh presign-put <key> [secs]
#                                                   # WRITE URL, so a box can
#                                                   # upload straight to R2
#   sh tools/dataset_store.sh pull <key> [dest]     # fetch here, then verify
#   sh tools/dataset_store.sh verify <key> [dest]   # size + sha256 against the pins
#   sh tools/dataset_store.sh box-cmd <key>         # print the curl+verify a pod should run
#   sh tools/dataset_store.sh release-keys          # the release checks' files (their two tables)
#   sh tools/dataset_store.sh stage-release "<ssh flags+target>"
#                                                   # stage every one of them
#   sh tools/dataset_store.sh release-job <script|command> [K=V...]
#                                                   # exit 0 when that job runs a check that reads them
#
# The keys, as pinned in bench/results/dataset_store/manifest.tsv:
#   gbm-bench/taxi/taxi_speed.npz               419,757,252
#   gbm-bench/istella/istella_speed.npz       2,248,281,826   (decoded; skips the 18 min parse)
#   gbm-bench/istella/istella-s-letor.tar.gz    472,129,615   (source, so a decode is reproducible)
#   gbm-bench/istella/istella_rank.npz          624,022,440   (query ids and the ranking test half)
#   gbm-bench/higgs/higgs_speed.npz           1,276,000,490   (decoded 11,000,000 x 28 float32; skips the 2.6 GB gzip and its parse)
#   gbm-bench/covtype/covtype_speed.npz          127,823,140   (decoded 581,012 x 54 float32 + int32 target; skips figshare)
#   gbm-bench/year/year_speed.npz               187,586,070   (decoded 515,345 x 90 float32; skips the 211 MB zip)
#   ann-bench/sift1m/sift1m.npz                 521,120,740   (TEXMEX SIFT1M decoded: base 1,000,000 x 128 f32,
#                                                               query 10,000 x 128, gt 10,000 x 100 int32; the ann lane's 1M floor)
#   corpus/enwik8/input.txt                     100,000,000   (neural, English kind)
#   corpus/pile_github/input.txt                 97,124,565   (neural, source-code kind)
#   vocab/mojolearn-bpe-50257-v1/ranks.tsv          967,306   (OUR 50,256-rank BPE vocabulary, trained by
#   vocab/mojolearn-bpe-50257-v1/tokenizer.json   1,977,368    tokenizer/train/train_main.mojo on the first
#                                                               10 MB of enwik8 + pile_github; derived from
#                                                               third-party text, so R2 only, never shipped;
#                                                               lane/tokenized-corpus 2026-09-18)
#   corpus/enwik8/tokens/mojolearn-bpe-50257-v1/tokens.i32   107,336,408   (enwik8 tokenized ONCE with it:
#   corpus/enwik8/tokens/mojolearn-bpe-50257-v1/manifest.json               26,834,102 int32 ids, schema
#                                                               mojolearn.byte-lm.tokens.v1, mojolearn.lm_corpus)
#
#   vocab/mojolearn-bpe-fineweb-edu-50257-v1/ranks.tsv       (THE GPT-3 SMALL RUN'S VOCABULARY, 2026-09-21: 50,256
#   vocab/mojolearn-bpe-fineweb-edu-50257-v1/tokenizer.json   ranks, min_frequency 2, trained by train_main.mojo on
#                                                               ALL of FineWeb-Edu 10BT shard 000, each of its 726
#                                                               row groups one document, every text followed by one
#                                                               0x0A: 3,470,451,588 bytes, sha256 2fdce568...; R2 only)
#   corpus/fineweb-edu-10BT/vocab-sample/000-rg0-19.txt         95,788,129   (row groups 0 to 19 of that shard as one
#                                                               document: the sample the builder was held to across
#                                                               the M4 and two rented x86 hosts, ranks 06a8b273...)
#
#   models/custom_models/<id>.onnx   (2026-12-15) THE SIX PRETRAINED NETWORKS' PREPARED ONNX FILES of the release
#                              check tests/native/release_pretrained.mojo (MNIST-12, MobileNet V3 Small, ResNet-18,
#                              ResNet-50, SmolLM2-135M, SqueezeNet 1.1; prepared by tests/custom_models/export_pretrained.py
#                              from the published sources pinned in tests/custom_models/cases.json, whose
#                              prepared.sha256 the check requires); derived from third-party weights, so R2 only, never
#                              committed or shipped; the check reads them from MOJOLEARN_PRETRAINED_DIR (default the
#                              local path here). Except (lane w526, Andrew 2026-12-21) mobilenet_v3_small.onnx and
#                              bert_tiny.onnx: the public verify runs them beside MNIST-12, so they are ALSO committed
#                              and shipped as package files (python_capi/mojolearn_capi/models/, each with its NOTICE,
#                              pinned in src/transformer/model_catalog.json "package"); tools/ops/prepare_verify_models.py
#                              pulls the stored file (or stores a fresh BERT-Tiny export with --push)
#   models/custom_models/hf_tokenizers/*   the Hugging Face tokenizer files and their reference answers of the release
#                              check tests/native/release_hf_tokenizers.mojo (tests/custom_models/hf_tokenizers.json)
#                              Every models/custom_models/<file> key has no catalog row: its local path is
#                              HOME/.cache/mojolearn-evidence/custom_models/<file> by rule (local_path_for), and its keys
#                              are the two tables' (`release-keys`), so a model added to a table needs only its pin
#                              (`manifest` hashes it when the file is here) and its push.
#
#   repo-data/<repo dir>.tar   (2026-11-25, lane data-out): a repo directory that tools still read but that left
#                              the checkout, as one deterministic tar; its per-file pins are tracked in
#                              bench/results/dataset_store/repo-data/<dir with / as @>.tsv and tools/repo_data.py
#                              is the one resolver (fetch, verify, install, pack, push). The local path below is a
#                              transport cache; the verified copy lives in $MOJOLEARN_EVIDENCE_ROOT/repo-data/.
#
# And one MULTI-SHARD group, whose members are keys in their own right:
#   corpus/fineweb-edu-10BT/tokens/mojolearn-bpe-fineweb-edu-50257-v1/   THE GPT-3 SMALL RUN'S TOKEN STREAM
#       tokens.i32.part00..06 + manifest.json   12,442,225,788 bytes of int32 ids in seven parts (a single
#       PUT is capped at 5 GB): shards 000..003 train, 013 held out, one document per row, through the
#       vocabulary above; sha256 of the joined stream 4cf7181b..., produced identically on three CPUs
#       (bench/results/fineweb_tokens_2026-09-22). A box joins the parts: cat tokens.i32.part0? > tokens.i32
#   corpus/fineweb-edu-10BT/NNN_00000.parquet  28,518,193,415 total, 14 shards
#                                                 (FineWeb-Edu sample-10BT, the
#                                                  corpus for a real LM run)
#
# BYTES NEED NOT PASS THROUGH THIS MACHINE. The FineWeb shards went
# HuggingFace -> rented box -> R2 directly: the box fetched each shard,
# computed its sha256 and PUT it with a presigned write URL minted here, then
# deleted it locally. At this Mac's ~8.9 MB/s upstream, pushing 28.5 GB from
# here would have cost about an hour of saturated uplink for bytes no local
# code reads. That is what `presign-put` exists for.
#
# Needs the aws CLI (S3-compatible mode) for push/list/presign; pull/verify
# need only curl and sha256sum/shasum. POSIX sh.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
# MOJOLEARN_DATASET_MANIFEST: the pins of another checkout (a lean worktree has no bench/results/; the measurement
# stage step passes the candidate's full source tree's manifest, tools/ops/measure_candidate.py)
MANIFEST="${MOJOLEARN_DATASET_MANIFEST:-$ROOT/bench/results/dataset_store/manifest.tsv}"
CREDS="${MOJOLEARN_R2_CREDS:-$HOME/.mojolearn_r2}"

# key <TAB> local path, relative to $HOME for data, $ROOT for corpora.
# Istella-S ships BOTH the decoded npz (what the arms read) and the source
# tarball (so a decode can be reproduced without the origin server).
catalog() {
    cat <<'EOF'
gbm-bench/taxi/taxi_speed.npz	HOME/datasets/gbm-bench/taxi/taxi_speed.npz
gbm-bench/istella/istella_speed.npz	HOME/datasets/gbm-bench/istella/istella_speed.npz
gbm-bench/istella/istella-s-letor.tar.gz	HOME/datasets/gbm-bench/istella/istella-s-letor.tar.gz
gbm-bench/istella/istella_rank.npz	HOME/datasets/gbm-bench/istella/istella_rank.npz
gbm-bench/higgs/higgs_speed.npz	HOME/datasets/gbm-bench/higgs/higgs_speed.npz
gbm-bench/covtype/covtype_speed.npz	HOME/datasets/gbm-bench/covtype/covtype_speed.npz
gbm-bench/year/year_speed.npz	HOME/datasets/gbm-bench/year/year_speed.npz
gbm-bench/epsilon/epsilon_X.npy	HOME/.cache/mojolearn/epsilon_X.npy
gbm-bench/epsilon/epsilon_y.npy	HOME/.cache/mojolearn/epsilon_y.npy
ann-bench/sift1m/sift1m.npz	HOME/datasets/ann-bench/sift1m/sift1m.npz
corpus/enwik8/input.txt	ROOT/src/training/corpus/enwik8/input.txt
corpus/pile_github/input.txt	ROOT/src/training/corpus/pile_github/input.txt
vocab/mojolearn-bpe-50257-v1/ranks.tsv	HOME/mojolearn-evidence/tokenized-corpus-sep18/vocab/mojolearn-bpe-50257-v1.ranks.tsv
vocab/mojolearn-bpe-50257-v1/tokenizer.json	HOME/mojolearn-evidence/tokenized-corpus-sep18/vocab/mojolearn-bpe-50257-v1.tokenizer.json
corpus/enwik8/tokens/mojolearn-bpe-50257-v1/tokens.i32	HOME/mojolearn-evidence/tokenized-corpus-sep18/lmcache/tokens/2b49720ec4d78c3c-3d547b17821cf465-d1048576/tokens.i32
corpus/enwik8/tokens/mojolearn-bpe-50257-v1/manifest.json	HOME/mojolearn-evidence/tokenized-corpus-sep18/lmcache/tokens/2b49720ec4d78c3c-3d547b17821cf465-d1048576/manifest.json
corpus/fineweb-edu-10BT/vocab-sample/000-rg0-19.txt	HOME/mojolearn-evidence/gpt3-small-vocab-sep21/fineweb-edu-10BT-000-rg0-19.txt
vocab/mojolearn-bpe-fineweb-edu-50257-v1/ranks.tsv	HOME/mojolearn-evidence/gpt3-small-vocab-sep21/m4-shard000/vocab.ranks.tsv
vocab/mojolearn-bpe-fineweb-edu-50257-v1/tokenizer.json	HOME/mojolearn-evidence/gpt3-small-vocab-sep21/m4-shard000/vocab.tokenizer.json
repo-data/experiments/six_lane_integration/measurements.tar	HOME/.cache/mojolearn/repo-data/experiments@six_lane_integration@measurements.tar
repo-data/bench/results/cut-bench-cold-20261122.tar	HOME/mojolearn-evidence/repo-data-tars/bench@results@cut-bench-cold-20261122.tar
EOF
}

# THE RELEASE CHECKS' FILES BY RULE: models/custom_models/<file> lives at HOME/.cache/mojolearn-evidence/custom_models/
# <file> here and on a box (the checks' default models directory: tests/native/release_pretrained.mojo models_dir), so
# no row per file is written above; `release-keys` lists them from the checks' own tables.
CUSTOM_MODELS_KEY=models/custom_models/
CUSTOM_MODELS_PATH=HOME/.cache/mojolearn-evidence/custom_models/

# The keys this machine pins and pushes: the catalog's, then the release checks' (one key a line)
local_keys() {
    catalog | cut -f1
    cmd_release_keys
}

# A MULTI-SHARD GROUP: one logical corpus held as many objects. The catalog
# above maps one key to exactly one file, which a 14-shard parquet corpus
# breaks, so a group names a key prefix, the directory its shards live in
# locally, and the shard file names. `push`, `verify` and `presign-put` take
# either a plain key or a group name; a group expands to one key per shard, so
# every shard still gets its own size+sha256 pin and nothing about the five
# single-file keys changes.
groups() {
    cat <<'EOF'
corpus/fineweb-edu-10BT	ROOT/src/training/corpus/fineweb-edu-10BT	000_00000.parquet 001_00000.parquet 002_00000.parquet 003_00000.parquet 004_00000.parquet 005_00000.parquet 006_00000.parquet 007_00000.parquet 008_00000.parquet 009_00000.parquet 010_00000.parquet 011_00000.parquet 012_00000.parquet 013_00000.parquet
corpus/fineweb-edu-10BT/tokens/mojolearn-bpe-fineweb-edu-50257-v1	ROOT/src/training/corpus/fineweb-edu-10BT/tokens/mojolearn-bpe-fineweb-edu-50257-v1	tokens.i32.part00 tokens.i32.part01 tokens.i32.part02 tokens.i32.part03 tokens.i32.part04 tokens.i32.part05 tokens.i32.part06 manifest.json
models/SmolLM2-360M	HOME/models/SmolLM2-360M	config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json
opponents/trees-linux-x86_64-cp311	HOME/opponent-wheels/trees-linux-x86_64-cp311	@file
opponents/rapids-linux-x86_64-cp311	HOME/opponent-wheels/rapids-linux-x86_64-cp311	@file
EOF
}

# A group whose member column is the literal `@file` keeps its member list in
# bench/results/dataset_store/groups/<group with / as __>.txt, one file name per
# line. A wheel set is sixty-odd files and a resolver picks the transitive
# closure, so an inline list here would be edited by hand every time a pin moves
# and would be wrong the first time somebody forgot. The sidecar is written by
# `tools/opponent_wheels.sh fetch` from what the resolver actually produced, and
# it is COMMITTED, so the set is still a pin a reviewer reads in a diff --
# a file that is not in the list is not staged and a file in the list that is
# not in manifest.tsv has no size or sha256 and refuses.
group_list_file() {
    printf '%s/bench/results/dataset_store/groups/%s.txt\n' \
        "$ROOT" "$(printf '%s' "$1" | tr '/' '@')"
}

is_group() { groups | cut -f1 | grep -qx "$1"; }

group_members() {
    _gm=$(groups | awk -F'\t' -v g="$1" '$1==g {print $3}')
    if [ "$_gm" = "@file" ]; then
        _glf=$(group_list_file "$1")
        [ -f "$_glf" ] || return 0
        sed -e 's/#.*//' -e 's/[[:space:]]*$//' "$_glf" | grep -v '^$'
        return 0
    fi
    printf '%s\n' "$_gm"
}
group_dir_for() { groups | awk -F'\t' -v g="$1" '$1==g {print $2}'; }

# Expand group names to their member keys; a plain key expands to itself.
expand_keys() {
    for _a in "$@"; do
        _mem=$(group_members "$_a")
        if [ -n "$_mem" ]; then
            for _m in $_mem; do echo "$_a/$_m"; done
        else
            echo "$_a"
        fi
    done
}

local_path_for() {
    _p=$(catalog | awk -F'\t' -v k="$1" '$1==k {print $2}')
    case "$1" in
        */../*|*/..) ;;  # never a path outside the models directory by rule
        "$CUSTOM_MODELS_KEY"?*) [ -n "$_p" ] || _p="$CUSTOM_MODELS_PATH${1#"$CUSTOM_MODELS_KEY"}" ;;
    esac
    if [ -z "$_p" ]; then
        # maybe a shard of a group: <group key>/<shard file name>
        _gd=$(group_dir_for "$(dirname "$1")")
        [ -n "$_gd" ] || return 1
        _p="$_gd/$(basename "$1")"
    fi
    case "$_p" in
        HOME/*) echo "$HOME/${_p#HOME/}" ;;
        ROOT/*) echo "$ROOT/${_p#ROOT/}" ;;
        *) echo "$_p" ;;
    esac
}

sha256_of() {
    if command -v sha256sum > /dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}
size_of() { wc -c < "$1" | tr -d ' '; }

load_creds() {
    [ -f "$CREDS" ] || { echo "no $CREDS (see the header of this script)" >&2; return 1; }
    # shellcheck disable=SC1090
    . "$CREDS"
    for v in R2_ACCOUNT_ID R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY R2_BUCKET; do
        eval "_val=\${$v:-}"
        [ -n "$_val" ] || { echo "$CREDS is missing $v" >&2; return 1; }
    done
    ENDPOINT="https://$R2_ACCOUNT_ID.r2.cloudflarestorage.com"
    # the aws CLI reads these from the environment, never from argv
    AWS_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID"
    AWS_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
    AWS_DEFAULT_REGION=auto
    export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_DEFAULT_REGION
}

need_aws() { command -v aws > /dev/null 2>&1 || { echo "the aws CLI is not installed" >&2; return 1; }; }

pinned() { awk -F'\t' -v k="$1" '$1==k {print $2"\t"$3}' "$MANIFEST" 2>/dev/null; }

cmd_manifest() {
    mkdir -p "$(dirname "$MANIFEST")"
    _tmp="$MANIFEST.new"
    : > "$_tmp"
    _missing=0
    _hashed=0
    _kept=0
    # keys come through `cut -f1`, NOT through IFS: a literal tab in an
    # `IFS=<tab> read` did not survive editing here and silently swallowed
    # every line into $key, so local_path_for matched nothing, `|| continue`
    # skipped all five files and this wrote an EMPTY manifest and exited 0.
    # An empty pin file is worse than no pin file, because `verify` then
    # reports "no pin" instead of a mismatch.
    # the catalog's keys and the release checks' (local_keys; tables that cannot be read add none, and their rows in
    # the old manifest are then carried forward below, never dropped)
    _lk=$(local_keys)
    for key in $_lk; do
        _lp=$(local_path_for "$key") || { echo "unknown key in catalog: $key" >&2; _missing=1; continue; }
        if [ ! -f "$_lp" ]; then
            # A catalog key this checkout cannot hash keeps its existing pin.
            # Before 2026-09-17 it was dropped, so a worktree without the corpus
            # files under training/ (src/training/ since 2026-12-09) rebuilt the manifest and silently un-pinned
            # enwik8 and pile_github while reporting success.
            _old=$(pinned "$key")
            if [ -n "$_old" ]; then
                printf '%s\t%s\n' "$key" "$_old" >> "$_tmp"
                _kept=$((_kept + 1))
                echo "not here, pin kept: $key ($_lp)" >&2
            else
                echo "MISSING locally, skipped: $key ($_lp)" >&2; _missing=1
            fi
            continue
        fi
        _sz=$(size_of "$_lp"); _sh=$(sha256_of "$_lp")
        printf '%s\t%s\t%s\n' "$key" "$_sz" "$_sh" >> "$_tmp"
        printf '%-44s %14s  %s\n' "$key" "$_sz" "$_sh"
        _hashed=$((_hashed + 1))
    done
    # GROUP MEMBERS ARE PINNED HERE TOO WHEN THEIR BYTES ARE ON THIS MACHINE.
    # Before 2026-09-17 every group member fell into the carry-forward block
    # below, because only `catalog` keys were hashed. That was right for
    # FineWeb, whose 28.5 GB is pinned by the box that fetched it and never
    # exists here -- and wrong for anything a group holds LOCALLY, which is
    # what an opponent wheel set is: `tools/opponent_wheels.sh fetch` resolves
    # it on this Mac, so this is the only machine that can pin it, and without
    # this loop `push` refused every wheel with "no pin".
    #
    # A member whose file is absent still keeps its pin, exactly as a catalog
    # key does, so running this in a checkout without the wheels cannot un-pin
    # what is already in R2.
    _grouped=0
    _groupkeys=""
    for _g in $(groups | cut -f1); do
        for key in $(expand_keys "$_g"); do
            _groupkeys="$_groupkeys $key"
            _lp=$(local_path_for "$key") || continue
            if [ ! -f "$_lp" ]; then
                _old=$(pinned "$key")
                [ -n "$_old" ] && printf '%s\t%s\n' "$key" "$_old" >> "$_tmp"
                continue
            fi
            _sz=$(size_of "$_lp"); _sh=$(sha256_of "$_lp")
            printf '%s\t%s\t%s\n' "$key" "$_sz" "$_sh" >> "$_tmp"
            _grouped=$((_grouped + 1))
        done
    done
    [ "$_grouped" = 0 ] || echo "hashed $_grouped group member(s) locally"

    # Rows this machine CANNOT hash are carried forward, not dropped. A
    # multi-shard corpus is pinned by the box that fetched it, and its bytes
    # deliberately never exist here; rebuilding the local pins must not
    # silently un-pin 28.5 GB that is sitting in R2. Only keys in the local
    # catalog and in the groups above are recomputed.
    _carried=0
    if [ -f "$MANIFEST" ]; then
        _localkeys="$_lk
$(printf '%s' "$_groupkeys" | tr ' ' '\n')"
        while IFS= read -r _row; do
            _k=$(printf '%s' "$_row" | cut -f1)
            [ -n "$_k" ] || continue
            printf '%s\n' "$_localkeys" | grep -qx "$_k" && continue
            printf '%s\n' "$_row" >> "$_tmp"
            _carried=$((_carried + 1))
        done < "$MANIFEST"
    fi
    # the refusal below counts only LOCALLY HASHED rows on purpose: carried
    # rows must never be able to disguise a catalog that resolved nothing.
    _rows=$(wc -l < "$_tmp" | tr -d ' ')
    if [ "$_hashed" = 0 ]; then
        rm -f "$_tmp"
        echo "REFUSING to write an empty manifest: nothing in the catalog resolved" >&2
        return 1
    fi
    LC_ALL=C sort -o "$_tmp" "$_tmp"
    mv "$_tmp" "$MANIFEST"
    echo "wrote $MANIFEST ($_rows pinned: $_hashed hashed here, $_kept kept unhashed, $_carried carried forward)"
    [ "$_missing" = 0 ] || echo "NOTE: some catalog entries were skipped (see above); push only what is pinned" >&2
}

cmd_push() {
    need_aws || return 1
    load_creds || return 1
    [ -f "$MANIFEST" ] || { echo "run 'manifest' first so pushes are pinned" >&2; return 1; }
    if [ "$#" -gt 0 ]; then _keys=$(expand_keys "$@"); else _keys=$(local_keys); fi
    for key in $_keys; do
        _lp=$(local_path_for "$key") || { echo "unknown key: $key" >&2; return 1; }
        [ -f "$_lp" ] || { echo "missing locally: $_lp" >&2; return 1; }
        echo "pushing $key ($(size_of "$_lp") bytes) ..."
        aws s3 cp "$_lp" "s3://$R2_BUCKET/$key" --endpoint-url "$ENDPOINT" --only-show-errors \
            || { echo "push FAILED: $key" >&2; return 1; }
        echo "  ok"
    done
}

cmd_list() {
    need_aws || return 1; load_creds || return 1
    aws s3 ls "s3://$R2_BUCKET/" --recursive --endpoint-url "$ENDPOINT"
}

cmd_presign() {
    need_aws || return 1; load_creds || return 1
    key="${1:?usage: presign <key> [seconds]}"; secs="${2:-7200}"
    aws s3 presign "s3://$R2_BUCKET/$key" --expires-in "$secs" --endpoint-url "$ENDPOINT"
}

# A presigned PUT, which `aws s3 presign` cannot mint: it signs GET only, so a
# box could read from R2 but never write to it, and every upload had to be run
# from this machine. That is the whole reason a 28.5 GB corpus looked like it
# needed an hour of Mac uplink. SigV4 is signed here in stdlib python3 (no
# boto3, so this works on a bare checkout); the secret is passed through the
# environment, never argv, and only the finished URL is printed.
#
# Hand the URL to a box INSIDE a piped script or a 0600 curl config file, the
# way cmd_stage does, so it never lands in the box's process list.
cmd_presign_put() {
    load_creds || return 1
    key="${1:?usage: presign-put <key|group> [seconds]}"; secs="${2:-7200}"
    for _k in $(expand_keys "$key"); do
        # load_creds only exports the AWS_* aliases, so the R2_* values are
        # handed to the child as an env prefix: visible to python, absent from
        # argv, and never exported into this shell's wider environment.
        R2_ACCOUNT_ID="$R2_ACCOUNT_ID" R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" \
        R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" R2_BUCKET="$R2_BUCKET" \
        PRESIGN_KEY="$_k" PRESIGN_SECS="$secs" python3 - <<'PY' || return 1
import datetime, hashlib, hmac, os, sys, urllib.parse

def sign(k, m):
    return hmac.new(k, m.encode(), hashlib.sha256).digest()

acct = os.environ["R2_ACCOUNT_ID"]
akid = os.environ["R2_ACCESS_KEY_ID"]
secret = os.environ["R2_SECRET_ACCESS_KEY"]
bucket = os.environ["R2_BUCKET"]
key = os.environ["PRESIGN_KEY"]
expires = int(os.environ["PRESIGN_SECS"])

host = "%s.r2.cloudflarestorage.com" % acct
now = datetime.datetime.now(datetime.timezone.utc)
amzdate = now.strftime("%Y%m%dT%H%M%SZ")
datestamp = now.strftime("%Y%m%d")
region, service = "auto", "s3"
scope = "%s/%s/%s/aws4_request" % (datestamp, region, service)
uri = "/" + urllib.parse.quote("%s/%s" % (bucket, key), safe="/~")
q = {"X-Amz-Algorithm": "AWS4-HMAC-SHA256",
     "X-Amz-Credential": "%s/%s" % (akid, scope),
     "X-Amz-Date": amzdate,
     "X-Amz-Expires": str(expires),
     "X-Amz-SignedHeaders": "host"}
cqs = "&".join("%s=%s" % (urllib.parse.quote(k2, safe="-_.~"),
                          urllib.parse.quote(v, safe="-_.~"))
               for k2, v in sorted(q.items()))
creq = "\n".join(["PUT", uri, cqs, "host:%s\n" % host, "host", "UNSIGNED-PAYLOAD"])
sts = "\n".join(["AWS4-HMAC-SHA256", amzdate, scope,
                 hashlib.sha256(creq.encode()).hexdigest()])
k = sign(("AWS4" + secret).encode(), datestamp)
for part in (region, service, "aws4_request"):
    k = sign(k, part)
sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
sys.stdout.write("https://%s%s?%s&X-Amz-Signature=%s\n" % (host, uri, cqs, sig))
PY
    done
}

# Accepts a group name, in which case every shard is checked against its pin.
cmd_verify() {
    key="${1:?usage: verify <key|group> [dest]}"
    if is_group "$key"; then
        [ "$#" -le 1 ] || { echo "verify <group> takes no dest" >&2; return 1; }
        _rc=0
        for _k in $(expand_keys "$key"); do verify_one "$_k" || _rc=1; done
        return "$_rc"
    fi
    verify_one "$@"
}

verify_one() {
    key="$1"
    dest="${2:-$(local_path_for "$key")}"
    _pin=$(pinned "$key")
    [ -n "$_pin" ] || { echo "no pin for $key in $MANIFEST" >&2; return 1; }
    _wsz=$(printf '%s' "$_pin" | cut -f1); _wsh=$(printf '%s' "$_pin" | cut -f2)
    [ -f "$dest" ] || { echo "missing: $dest" >&2; return 1; }
    _sz=$(size_of "$dest")
    [ "$_sz" = "$_wsz" ] || { echo "$key size $_sz, pinned $_wsz" >&2; return 1; }
    _sh=$(sha256_of "$dest")
    [ "$_sh" = "$_wsh" ] || { echo "$key sha256 $_sh, pinned $_wsh" >&2; return 1; }
    echo "ok: $key $_sz bytes sha256 $_sh"
}

cmd_pull() {
    key="${1:?usage: pull <key> [dest]}"
    dest="${2:-$(local_path_for "$key")}"
    mkdir -p "$(dirname "$dest")"
    url=$(cmd_presign "$key" 7200) || return 1
    # -C - so a partial file resumes instead of restarting, the failure mode
    # that cost this project two legs on 2026-09-11 and 2026-09-12
    curl -sS -C - --retry 8 --retry-delay 5 --retry-all-errors -o "$dest" "$url" || return 1
    cmd_verify "$key" "$dest"
}

# What a rented box should run: a self-verifying fetch of the presigned URL its
# caller sets as the shell variable URL ahead of it (`stage` pipes both), so no
# secret ever reaches the box.
cmd_box_cmd() {
    key="${1:?usage: box-cmd <key>}"
    _pin=$(pinned "$key")
    [ -n "$_pin" ] || { echo "no pin for $key" >&2; return 1; }
    _wsz=$(printf '%s' "$_pin" | cut -f1); _wsh=$(printf '%s' "$_pin" | cut -f2)
    _lp=$(local_path_for "$key")
    # The box path mirrors this Mac's checkout path under /root when the
    # checkout is under $HOME. A checkout elsewhere (a worktree under
    # /private/tmp, which is where lanes launch from) used to fall back to
    # /root/<basename>, and two corpus keys are both named input.txt: on
    # 2026-09-13 two Hot Aisle legs staged enwik8 to /root/input.txt, then
    # pile_github to the same file, read enwik8's 100,000,000 bytes against
    # pile_github's 97,124,565 pin and FAILED the whole staging. The fallback
    # is keyed on the R2 key itself, which is unique by construction.
    #
    # MOJOLEARN_STAGE_BOX_HOME replaces /root as the box's home (default
    # /root, unchanged for every Linux leg). A remote Mac benchmark box has no
    # writable /root, so tools/bench_board.py's Apple leg stages with its
    # absolute home, e.g. MOJOLEARN_STAGE_BOX_HOME=/Users/bench.
    _bh="${MOJOLEARN_STAGE_BOX_HOME:-/root}"
    case "$_lp" in "$HOME"/*) _rp="$_bh/${_lp#"$HOME"/}" ;; *) _rp="$_bh/r2-stage/$key" ;; esac
    # THE BOX SCRIPT (audit w425a, 2026-12-16). The URL reaches curl as a config line on its standard input (-K -),
    # never in its argument list: an argument is in the box's process table, which any user of the box reads (it was
    # `curl ... "$URL"`). The transfer lands in <path>.part and is moved to <path> only when its size and SHA-256 are
    # the pins', so a reader (the release checks, a measurement arm) never takes a partial or wrong file (it was
    # written in place: an interrupted fetch left a short file where the reader looks). An interrupted transfer resumes
    # from its .part (-C -); a .part already at the pinned size is only hashed; one longer than the pin, or one whose
    # hash is wrong, is dropped. Every path is quoted (a home with a space).
    cat <<EOF
# run ON THE BOX; \$URL is a presigned URL minted on the Mac (no credentials here); it reaches curl on stdin only
mkdir -p "\$(dirname "$_rp")" || exit 1
# macOS ships shasum, not sha256sum (a remote Mac is a box too)
sha_of() { if command -v sha256sum > /dev/null 2>&1; then sha256sum "\$1" | cut -d' ' -f1; else shasum -a 256 "\$1" | cut -d' ' -f1; fi; }
size_of() { wc -c < "\$1" | tr -d ' '; }
# already there at the pinned size and hash: kept, nothing fetched (a restaged box keeps its files)
if [ -f "$_rp" ] && [ "\$(size_of "$_rp")" = "$_wsz" ] && [ "\$(sha_of "$_rp")" = "$_wsh" ]; then
    echo "ok $_rp $_wsz $_wsh (already staged)"; exit 0
fi
rm -f "$_rp"
part="$_rp.part"
if [ -f "\$part" ] && [ "\$(size_of "\$part")" -gt "$_wsz" ]; then rm -f "\$part"; fi
if [ ! -f "\$part" ] || [ "\$(size_of "\$part")" != "$_wsz" ]; then
    printf 'url = "%s"\n' "\$URL" | curl -sS -C - --retry 8 --retry-delay 5 --retry-all-errors -K - -o "\$part" \\
        || { echo "fetch failed; the partial transfer stays in \$part and the next staging resumes it" >&2; exit 1; }
fi
got_size=\$(size_of "\$part")
if [ "\$got_size" != "$_wsz" ]; then
    echo "size \$got_size, pinned $_wsz" >&2
    [ "\$got_size" -lt "$_wsz" ] || rm -f "\$part"
    exit 1
fi
got_sha=\$(sha_of "\$part")
[ "\$got_sha" = "$_wsh" ] || { echo "sha256 \$got_sha, pinned $_wsh" >&2; rm -f "\$part"; exit 1; }
mv -f "\$part" "$_rp" || exit 1
echo "ok $_rp \$got_size \$got_sha"
EOF
}

# Put keys onto a rented box, verified, without any credential leaving here.
#
#   sh tools/dataset_store.sh stage "-p 11827 root@1.2.3.4" <key> [key...]
#
# For each key: mint a short-lived presigned URL locally, then pipe a
# self-verifying fetch script to the box over stdin. The URL travels INSIDE the
# piped script, not in argv, so it never appears in the box's process list; the
# R2 secret never leaves this machine at all. The box fetches with curl -C - and
# refuses the file unless its size AND sha256 equal the committed pins, so a
# truncated transfer cannot quietly become a dataset -- which is exactly how a
# pointwise leg once measured synthclf while believing it had Istella-S.
#
# Any leg can call this after renting. It deliberately does NOT edit the
# per-lane body scripts under bench/results/, because those are the record of
# what a given night actually ran.
#
# PARALLEL PLAN (HARD RULE, 2026-11-07): the keys are independent, so every key's presign and box fetch runs at once
# (one ssh each; the box's downloads and hashes then use its cores and its link together), up to
# MOJOLEARN_STAGE_JOBS at a time (default 8: a dozen concurrent sshd sessions is what a RunPod container's sshd accepts
# without refusing). Every key is checked for its pin before any starts; a failure of any key fails the call after all
# have finished, each failure named. A key already on the box at its pins is hashed and kept (cmd_box_cmd), so staging
# again before every job costs the hashes only.
stage_one() {  # <target> <key> <log>: one key's presign and verified fetch on the box
    _url=$(cmd_presign "$2" 7200) || { echo "presign FAILED: $2" > "$3"; return 1; }
    # shellcheck disable=SC2086
    { printf "URL='%s'\n" "$_url"; cmd_box_cmd "$2"; } | ssh -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR $1 "${MOJOLEARN_STAGE_REMOTE_SH:-sh -s}" > "$3" 2>&1
}

cmd_stage() {
    target="${1:?usage: stage \"<ssh flags+target>\" <key> [key...]}"; shift
    [ "$#" -gt 0 ] || { echo "no keys given" >&2; return 1; }
    [ -f "$MANIFEST" ] || { echo "no $MANIFEST; run 'manifest' first" >&2; return 1; }
    _keys=$(expand_keys "$@")
    for key in $_keys; do
        # (a key with no catalog row stages to <box home>/r2-stage/<key>, where the measurement arms look:
        # tools/bench_board_algos.py; the release checks' keys have their path by rule, local_path_for)
        [ -n "$(pinned "$key")" ] || { echo "no pin for $key in $MANIFEST" >&2; return 1; }
    done
    _logs=$(mktemp -d "${TMPDIR:-/tmp}/dataset-stage.XXXXXX") || return 1
    # POSIX sh has no `wait -n`: keys start in waves of _max, each writes its own exit code (<n>.rc) beside its log
    _max=${MOJOLEARN_STAGE_JOBS:-8}; _run=0; _staged=0
    for key in $_keys; do
        _staged=$((_staged + 1))
        echo "staging $key ..."
        ( stage_one "$target" "$key" "$_logs/$_staged.log"; echo "$?" > "$_logs/$_staged.rc" ) &
        _run=$((_run + 1))
        if [ "$_run" -ge "$_max" ]; then wait; _run=0; fi
    done
    wait
    _failed=0; _n=0
    for key in $_keys; do
        _n=$((_n + 1))
        if [ "$(cat "$_logs/$_n.rc" 2> /dev/null)" = 0 ]; then
            tail -n 1 "$_logs/$_n.log"
        else
            echo "staging FAILED: $key: $(tail -n 2 "$_logs/$_n.log" 2> /dev/null | tr '\n' ' ')" >&2; _failed=$((_failed + 1))
        fi
    done
    rm -rf "$_logs"
    [ "$_failed" = 0 ] || { echo "$_failed of $_staged key(s) FAILED" >&2; return 1; }
    echo "staged $_staged key(s); the box verified each against the pins"
}

# THE RELEASE CHECKS' FILES (job cpc1-0011, 2026-12-16: release_pretrained_check failed on six absent
# models/custom_models/*.onnx on the CPU box; release_hf_tokenizers_check reads hf_tokenizers/*). The keys are read from
# the two tables the checks themselves read, so the list exists once: tests/custom_models/cases.json (each
# "pretrained" model's prepared "file") and tests/custom_models/hf_tokenizers.json (the reference answers' "file" and each model's "file"),
# each as models/custom_models/<file> (a local path by rule: local_path_for, CUSTOM_MODELS_PATH). A key with no pin is
# refused by `stage` before any fetch, by name. On the box they land under <box home>/.cache/mojolearn-evidence/
# custom_models/ (box home /root, or MOJOLEARN_STAGE_BOX_HOME), the checks' default models directory
# (tests/native/release_pretrained.mojo models_dir: $HOME/.cache/... with HOME=/root, tools/gpu_queue_box.sh), and stay
# there between jobs. Called by tools/nvidia_central.sh central_submit and tools/do_amd_steward.sh run for every job
# `release-job` names.
cmd_release_keys() {
    python3 - "$ROOT/tests/custom_models/cases.json" "$ROOT/tests/custom_models/hf_tokenizers.json" \
        "$CUSTOM_MODELS_KEY" <<'PY'
import json, sys
cases, hf = (json.load(open(p)) for p in sys.argv[1:3])
files = [m["prepared"]["file"] for m in cases["pretrained"].values() if isinstance(m, dict) and "prepared" in m]
files += [v["file"] for k, v in hf.items() if k.startswith("reference")] + [m["file"] for m in hf["models"].values()]
for f in dict.fromkeys(files):
    # a table's file is a path inside the models directory: never absolute, never through ..
    if not f or f.startswith("/") or ".." in f.split("/") or any(c.isspace() for c in f):
        sys.exit("a release check's file is not a plain path inside the models directory: %r" % f)
    print(sys.argv[3] + f)
PY
}

cmd_stage_release() {
    target="${1:?usage: stage-release \"<ssh flags+target>\"}"
    _rk=$(cmd_release_keys) || { echo "could not read the release checks' tables" >&2; return 1; }
    # shellcheck disable=SC2086
    cmd_stage "$target" $_rk
}

# THE CHECKS THAT READ THE RELEASE FILES (the two whose tables `release-keys` reads), by the names a job's NC_FILTER
# globs match (tools/ops/native_checks_report.py select)
RELEASE_FILE_CHECKS="release_pretrained_check release_hf_tokenizers_check"

# release-job <script or command> [K=V ...]: exit 0 when a job of that script (or a command naming it), with those
# environment words, runs a check that reads the release files, so its submit stages them first; 1 for every other
# job, which stages nothing (audit w425a: the one rule tools/nvidia_central.sh central_submit and
# tools/do_amd_steward.sh run both ask; they had two different copies). Those jobs:
#   * the CPU box's checks (cpu_box_checks_job.sh) at the release tier or in a recording run (CPU_CHECK_TIER=release,
#     MOJOLEARN_RELEASE_RECORD=1): the affected and main tiers hold the release checks back (check_tiers.py);
#   * a device-column job (native_checks_gpu_job.sh), which runs every check of the gpu column, the release checks
#     included, and the release's GPU gate (release_core_columns.py, or capi_gpu_gate_job.sh alone when every column is
#     carried: lane w507, the gate runs the device column's checks itself);
# less a job that runs no check (NC_KEYS_ONLY=1: the keys, then stop) and a job whose NC_FILTER (comma-separated
# globs, `%` for `*`; quotes around it are removed, as the job's shell removes them) matches neither of
# RELEASE_FILE_CHECKS. The words are read with pathname expansion off, so a
# glob in a word is only text here.
cmd_release_job() {
    set -f
    release_job_words "$@"
    _rj=$?
    set +f
    return "$_rj"
}

release_job_words() {
    # shellcheck disable=SC2048
    _w=" $(printf '%s ' $*)"
    case "$_w" in
        # (lane w507) the release's GPU gate job runs the device column's checks, release checks among them
        # (tools/ops/capi_gpu_gate_job.sh CAPI_DEVICE_CHECKS), and its fast checks may be release checks too
        *native_checks_gpu_job.sh*|*release_core_columns.py*|*capi_gpu_gate_job.sh*) ;;
        *cpu_box_checks_job.sh*)
            case "$_w" in *" CPU_CHECK_TIER=release "*|*" MOJOLEARN_RELEASE_RECORD=1 "*) ;; *) return 1 ;; esac ;;
        *) return 1 ;;
    esac
    case "$_w" in *" NC_KEYS_ONLY=1 "*) return 1 ;; esac
    _filter=""
    # shellcheck disable=SC2048
    for _a in $*; do
        case "$_a" in NC_FILTER=*) _filter=${_a#NC_FILTER=} ;; esac
    done
    # A QUOTED FILTER (lane w507, 2026-12-19: `NC_FILTER='release_%' bash tools/ops/native_checks_gpu_job.sh` through
    # tools/do_amd_steward.sh run kept its quotes, matched no release check and staged nothing): the quotes the shell
    # would remove are removed here too
    _filter=$(printf '%s' "$_filter" | tr -d "'\"")
    [ -n "$_filter" ] || return 0
    for _g in $(printf '%s' "$_filter" | tr ',%' ' *'); do
        for _c in $RELEASE_FILE_CHECKS; do
            # shellcheck disable=SC2254
            case "$_c" in $_g) return 0 ;; esac
        done
    done
    return 1
}

# put-file <local file> <key>: upload one file that is not a pinned dataset (box log archives, run records) to R2 under <key>.
# Andrew 2026-10-10: box logs go to R2 by default (archive_box.sh calls this every time), so no run's logs live only on a rented box.
cmd_put_file() {
    need_aws || return 1
    load_creds || return 1
    _lp="${1:?usage: put-file <local file> <key>}"; key="${2:?usage: put-file <local file> <key>}"
    [ -f "$_lp" ] || { echo "missing locally: $_lp" >&2; return 1; }
    case "$key" in measurements/*|boards/*|logs/*) ;; *) echo "put-file keys live under measurements/, boards/ or logs/: $key" >&2; return 1;; esac
    echo "putting $key ($(size_of "$_lp") bytes) ..."
    aws s3 cp "$_lp" "s3://$R2_BUCKET/$key" --endpoint-url "$ENDPOINT" --only-show-errors || { echo "put FAILED: $key" >&2; return 1; }
    echo "  ok"
}

case "${1:-}" in
    stage)    shift; cmd_stage "$@" ;;
    stage-release) shift; cmd_stage_release "$@" ;;
    release-keys) shift; cmd_release_keys "$@" ;;
    release-job) shift; cmd_release_job "$@" ;;
    manifest) shift; cmd_manifest "$@" ;;
    push)     shift; cmd_push "$@" ;;
    put-file) shift; cmd_put_file "$@" ;;
    list)     shift; cmd_list "$@" ;;
    presign)  shift; cmd_presign "$@" ;;
    presign-put) shift; cmd_presign_put "$@" ;;
    pull)     shift; cmd_pull "$@" ;;
    verify)   shift; cmd_verify "$@" ;;
    box-cmd)  shift; cmd_box_cmd "$@" ;;
    *) sed -n '2,40p' "$0"; exit 2 ;;
esac
