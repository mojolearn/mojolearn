#!/bin/bash
# tools/amd_stock.sh -- READ-ONLY: is a 1x MI300X-class AMD GPU (gfx942) in stock anywhere right now? (lane
# hotaisle-restore-1, 2026-12-01: DigitalOcean had no MI300X for three days and the 0.9.0 AMD column had nothing to
# run on; the orchestrator's watcher calls this.)
#
#   tools/amd_stock.sh
#
# One line per provider, asked AT ONCE (three read-only GETs, no lock, no rental, no key printed):
#   STOCK <provider> <size> <where> $<price>/h [...]     or     NO-STOCK <provider>: <why>
# providers, in the release's order: digitalocean (tools/do_amd_steward.sh stock: gpu-mi300x1-192gb, else
# gpu-mi325x1-256gb), hotaisle (tools/hotaisle_amd.sh stock: a 1x MI300X VM only; its line carries the billing
# minimum), runpod ("AMD Instinct MI300X OAM", 1 GPU; RunPod is not a gate route today: reported for the watcher only).
# An API error is a NO-STOCK line that says "error", never silence. Exit 0 when any provider has stock, 3 when none.
# MOJOLEARN_AMD_STOCK_DO / _HOTAISLE (commands) and MOJOLEARN_RUNPOD_GRAPHQL exist for tools/test_hotaisle_amd.py.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DO_CMD=${MOJOLEARN_AMD_STOCK_DO:-"bash '$ROOT/tools/do_amd_steward.sh' stock"}
HA_CMD=${MOJOLEARN_AMD_STOCK_HOTAISLE:-"bash '$ROOT/tools/hotaisle_amd.sh' stock"}
RP_API=${MOJOLEARN_RUNPOD_GRAPHQL:-https://api.runpod.io/graphql}
RP_KEY=${MOJOLEARN_RUNPOD_KEY_FILE:-$HOME/.mojolearn_runpod_key}
RP_GPU="AMD Instinct MI300X OAM"
T="$(mktemp -d "${TMPDIR:-/tmp}/amd-stock.XXXXXX")"
trap 'rm -rf "$T"' EXIT

relabel() {  # <provider> <rc> <out file> <err file>: the wrapper's `STOCK amd ...` / `NO-STOCK amd: ...` relabelled
    _last=$(grep -E '^(NO-)?STOCK ' "$3" | tail -n 1)
    case "$2:$_last" in
        0:"STOCK amd "*) echo "STOCK $1 ${_last#STOCK amd }" ;;
        3:"NO-STOCK amd: "*) echo "NO-STOCK $1: $(printf '%s' "${_last#NO-STOCK amd: }" | sed 's/^hotaisle: //')" ;;
        *) echo "NO-STOCK $1: error (rc $2): $(tail -n 1 "$4" 2>/dev/null | cut -c1-200)" ;;
    esac
}

runpod() {
    if [ ! -s "$RP_KEY" ]; then echo "NO-STOCK runpod: error: no key file $RP_KEY"; return; fi
    ( umask 077; printf 'header = "Authorization: Bearer %s"\n' "$(tr -d ' \r\n\t' < "$RP_KEY")" > "$T/rp.curlrc" )
    _c=$(curl -s -m 30 -K "$T/rp.curlrc" -o "$T/rp.json" -w '%{http_code}' -H 'Content-Type: application/json' "$RP_API" \
        -d '{"query":"query { gpuTypes { id lowestPrice(input:{gpuCount:1}) { stockStatus uninterruptablePrice } } }"}') || _c=000
    rm -f "$T/rp.curlrc"
    if [ "$_c" != 200 ]; then echo "NO-STOCK runpod: error: the GPU types query answered HTTP $_c"; return; fi
    RP_GPU="$RP_GPU" python3 - "$T/rp.json" <<'PY' || echo "NO-STOCK runpod: error: unreadable GPU types answer"
import json, os, sys
gpu = os.environ["RP_GPU"]
d = json.load(open(sys.argv[1]))["data"]["gpuTypes"]
lp = next(((g.get("lowestPrice") or {}) for g in d if g.get("id") == gpu), None)
if lp is None:
    print("NO-STOCK runpod: RunPod lists no %r" % gpu)
elif not lp.get("stockStatus"):
    print("NO-STOCK runpod: no %s in stock for 1 GPU" % gpu)
else:
    price = lp.get("uninterruptablePrice")
    print("STOCK runpod 1x-MI300X-OAM stock=%s %s/h" % (lp["stockStatus"], "$%.2f" % price if price else "$?"))
PY
}

# the three asks run at once (independent read-only GETs)
( rc=0; bash -c "$DO_CMD" > "$T/do.out" 2> "$T/do.err" || rc=$?; relabel digitalocean "$rc" "$T/do.out" "$T/do.err" > "$T/1" ) &
( rc=0; bash -c "$HA_CMD" > "$T/ha.out" 2> "$T/ha.err" || rc=$?; relabel hotaisle "$rc" "$T/ha.out" "$T/ha.err" > "$T/2" ) &
( runpod > "$T/3" 2>/dev/null ) &
wait
for n in 1:digitalocean 2:hotaisle 3:runpod; do
    [ -s "$T/${n%%:*}" ] || echo "NO-STOCK ${n#*:}: error: the check printed nothing" > "$T/${n%%:*}"
done
cat "$T/1" "$T/2" "$T/3"
if cat "$T/1" "$T/2" "$T/3" | grep -q '^STOCK '; then exit 0; fi
exit 3
