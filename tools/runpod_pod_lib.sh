# tools/runpod_pod_lib.sh -- sourced, never run. The RunPod pod primitives of
# tools/runpod_cpu_leg.sh (2026-09-15), lifted verbatim so a second runner does
# not retype them: the key kept out of every argv, the REST call, the body
# reader, the DELETE that tries v1 then v2, the verify-gone that needs BOTH a
# 404/TERMINATED GET and absence from the listing, and the Mac dead-man.
# tools/dev_pod.sh and tools/nvidia_central.sh use it (the old release wheel
# smoke, its first user from 2026-09-22, is deleted). runpod_cpu_leg.sh still
# carries its own copy; it can source this file once the CPU build-box lane
# (lane/release-cpu-build-box), which edits that runner, has landed.
#
# The caller sets: TMPD (private temp dir), CURLRC (a path inside it),
# POD_NAME, and defines die(). Nothing here creates a pod.
RP_V1=${RP_V1:-${RP:-https://rest.runpod.io/v1}}
RP=${RP:-$RP_V1}
RP_V2=${RP_V2:-https://api.runpod.io/v2}
RP_API_VERSION=${RP_API_VERSION:-1}
# The GraphQL fallback (tools/runpod_graphql.py, 2026-12-03, lane runpod-graphql): when the REST host is
# unreachable (DNS failure, HTTP 000, 5xx, Cloudflare 530) a list, get or delete is answered through
# https://api.runpod.io/graphql with the same REST-shaped body, so every check below is unchanged. A create falls
# back only when the REST request provably never reached RunPod (see decide() there). MOJOLEARN_RUNPOD_VIA=rest
# turns the fallback off, =graphql skips REST. RP_VIA says which answered the last rp_call.
RP_GQL=${RP_GQL:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd)/runpod_graphql.py}
RP_VIA=rest

rp_select_api() {
    case "$1" in
        1) RP=$RP_V1 ;;
        2) RP=$RP_V2 ;;
        *) echo "invalid persisted RunPod API version: $1" >&2; return 2 ;;
    esac
    RP_API_VERSION=$1
}

load_key() {
    _kf="${MOJOLEARN_RUNPOD_KEY_FILE:-$HOME/.mojolearn_runpod_key}"
    if [ -z "${RUNPOD_API_KEY:-}" ] && [ -f "$_kf" ]; then
        _perm=$(stat -c '%a' "$_kf" 2>/dev/null || stat -f '%OLp' "$_kf" 2>/dev/null)
        [ "$_perm" = 600 ] || die "key file $_kf is mode $_perm, must be 600"
        RUNPOD_API_KEY=$(cat "$_kf")
    fi
    [ -n "${RUNPOD_API_KEY:-}" ] || return 1
    export RUNPOD_API_KEY
    ( umask 077; printf 'header = "Authorization: Bearer %s"\nsilent\nshow-error\n' "$RUNPOD_API_KEY" > "$CURLRC" )
    return 0
}

rp_call() {  # METHOD URL [json file]; sets RP_CODE and RP_VIA, body in $TMPD/rp.body
    : > "$TMPD/rp.body"
    RP_VIA=rest; _rp_exit=0
    if [ "${MOJOLEARN_RUNPOD_VIA:-auto}" = graphql ]; then
        RP_CODE=000; _rp_exit=6
    elif [ -n "${3:-}" ]; then
        RP_CODE=$(curl -K "$CURLRC" --max-time 60 -o "$TMPD/rp.body" -w '%{http_code}' -X "$1" \
            -H 'Content-Type: application/json' --data-binary "@$3" "$2" 2>>"$TMPD/curl.err") || _rp_exit=$?
    else
        RP_CODE=$(curl -K "$CURLRC" --max-time 60 -o "$TMPD/rp.body" -w '%{http_code}' -X "$1" "$2" 2>>"$TMPD/curl.err") || _rp_exit=$?
    fi
    [ "$_rp_exit" = 0 ] || RP_CODE=000
    case "$RP_CODE" in 2*|3*|4*) return 0 ;; esac
    if python3 "$RP_GQL" decide "$1" "$RP_CODE" "$_rp_exit" "$2" 2>>"$TMPD/curl.err"; then
        echo "rp_call: REST $1 $2 -> HTTP $RP_CODE (curl exit $_rp_exit); answered through GraphQL" >> "$TMPD/curl.err"
        RP_CODE=$(python3 "$RP_GQL" --curlrc "$CURLRC" rest "$1" "$2" "$TMPD/rp.body" ${3:+"$3"} 2>>"$TMPD/curl.err") || RP_CODE=000
        RP_VIA=graphql
    fi
    return 0
}

rp_py() {  # python over the parsed body `d` (a list becomes {"items": [...]})
    python3 - "$TMPD/rp.body" "$RP_API_VERSION" "$@" <<'PYEOF' 2>/dev/null || true
import json, re, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)
raw_pods = d if isinstance(d, list) else (d.get("items", d.get("pods")) if isinstance(d, dict) else None)
valid_pods = isinstance(raw_pods, list) and all(
    isinstance(p, dict) and isinstance(p.get("id"), str) and p["id"] for p in raw_pods)
if sys.argv[2] == '2' or isinstance(d, dict) and 'pagination' in d:
    page = d.get('pagination') if isinstance(d, dict) else None
    valid_pods = valid_pods and isinstance(page, dict) and page.get('hasNextPage') is False and 'nextCursor' in page and page['nextCursor'] is None
if isinstance(d, list):
    d = {"items": d}
what = sys.argv[3]
pods = d.get("items") or d.get("pods") or []
if what == "id":
    pod_id = d.get("id")
    if isinstance(pod_id, str) and re.fullmatch(r'[A-Za-z0-9_-]+', pod_id):
        print(pod_id)
elif what == "cost":
    print(d.get("cost", d.get("costPerHr") or d.get("adjustedCostPerHr") or ""))
elif what == "ssh":
    if sys.argv[2] == '2':
        direct = (d.get('ssh') or {}).get('direct')
        if isinstance(direct, dict):
            host, port, user = direct.get('host'), direct.get('port'), direct.get('username')
            if (isinstance(host, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.:-]*', host)
                and isinstance(user, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]*', user)
                and type(port) is int and 1 <= port <= 65535):
                print('-p %s %s@%s' % (port, user, host))
        sys.exit(0)
    ip = d.get("publicIp") or ""
    pm = d.get("portMappings") or {}
    port = pm.get("22") if isinstance(pm, dict) else ""
    if ip and port:
        print("-p %s root@%s" % (port, ip))
elif what == "status":
    print(d.get("status") or d.get("desiredStatus") or "")
elif what == "names":
    for p in pods:
        print("%s\t%s\t%s\t%s" % (p.get("id"), p.get("name"), p.get("status", p.get("desiredStatus")), p.get("cost", p.get("costPerHr"))))
elif what == "byname":
    if valid_pods:
        print(" ".join(str(p.get("id")) for p in pods if p.get("name") == sys.argv[4]))
elif what == "listingvalid":
    print("yes" if valid_pods else "no")
elif what == "hasid":
    if valid_pods:
        print("yes" if any(p.get("id") == sys.argv[4] for p in raw_pods) else "no")
PYEOF
}

verify_gone() {  # pod id; 0 when the API says it is gone
    _i=1
    while [ "$_i" -le 8 ]; do
        rp_call GET "$RP/pods/$1"
        _code=$RP_CODE
        _st=$(rp_py status)
        rp_call GET "$RP/pods"
        _list_code=$RP_CODE
        _valid=$(rp_py listingvalid)
        _listed=$(rp_py hasid "$1")
        if { [ "$_code" = 404 ] || { [ "$_code" = 200 ] && [ "$_st" = TERMINATED ]; }; } &&
           { case "$_list_code" in 2*) true ;; *) false ;; esac; } &&
           [ "$_valid" = yes ] && [ "$_listed" = no ]; then
            echo "  VERIFIED: $1 is gone (GET pod HTTP $_code${_st:+ status $_st}; not in the pod listing)"
            return 0
        fi
        echo "  $1 not yet gone (GET HTTP $_code status '${_st:-?}', listed=$_listed), attempt $_i/8"
        sleep 10
        _i=$((_i + 1))
    done
    return 1
}

delete_pod() {
    _fallback=$RP_V2; [ "$RP" != "$RP_V2" ] || _fallback=$RP_V1
    for _u in "$RP/pods/$1" "$_fallback/pods/$1"; do
        rp_call DELETE "$_u"
        echo "  DELETE $_u -> HTTP $RP_CODE"
        case "$RP_CODE" in 2*|404) break ;; esac
    done
}

# pod_token_check_cmd POD_ID: the shell a caller runs ON the pod (over ssh) to prove the watchdog's credential
# answers: prints TOKEN_GET_<http code>. REST GET first; when REST gives no 200 (2026-12-04: rest.runpod.io
# NXDOMAIN) the same credential reads the pod through GraphQL (tools/runpod_graphql.py's endpoint), and only a
# GraphQL answer that names this pod counts as 200. Plain curl: the pod may have no python.
pod_token_check_cmd() {
    case "$1" in ''|*[!A-Za-z0-9_-]*) echo "echo TOKEN_GET_000"; return 1 ;; esac
    sed -e "s|@POD@|$1|g" -e "s|@RP@|$RP|g" -e "s|@GQL@|${MOJOLEARN_RUNPOD_GRAPHQL:-https://api.runpod.io/graphql}|g" <<'TOKEN_EOF'
c=$(curl -s --max-time 20 -o /dev/null -w '%{http_code}' -K /tmp/mojolearn-lease.curlrc @RP@/pods/@POD@); if [ "$c" != 200 ]; then g=$(curl -s --max-time 20 -X POST -H 'Content-Type: application/json' -K /tmp/mojolearn-lease.curlrc --data-binary '{"query":"query { pod(input: {podId: \"@POD@\"}) { id } }"}' @GQL@); if printf '%s' "$g" | grep -q '"id": *"@POD@"'; then echo "TOKEN_VIA_GRAPHQL (REST $c)"; c=200; fi; fi; echo TOKEN_GET_$c
TOKEN_EOF
}

write_deadman() {  # dir seconds; composes and checks, never arms
    ( umask 077; mkdir -p "$1"; if [ -f "$CURLRC" ]; then cp "$CURLRC" "$1/curlrc"; else : > "$1/curlrc"; fi )
    # the GraphQL fallback travels with the dead-man: a worktree removed later cannot take it away
    cp "$RP_GQL" "$1/runpod_graphql.py" || return 1
    cat > "$1/deadman.sh" <<'DM_EOF'
#!/bin/sh
# tools/runpod_pod_lib.sh's Mac dead-man: ends the pod if the runner is gone.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
sleep @SECS@
echo "$(date -u +%FT%TZ) dead-man firing for @NAME@" >> "$D/deadman.log"
# Bounded requests and retries. On uncertainty preserve the credential for
# manual recovery and report failure; never call an unverified DELETE gone.
read_pods() {
    python3 - "$D/pods.json" "$1" "$2" <<'PODS'
import json, sys
value = json.load(open(sys.argv[1]))
pods = value if isinstance(value, list) else value.get('items', value.get('pods')) if isinstance(value, dict) else None
if not isinstance(pods, list) or not all(isinstance(p, dict) and isinstance(p.get('id'), str) and p['id'] for p in pods):
    raise SystemExit('invalid pod listing schema')
if '@API@' == '2' or isinstance(value, dict) and 'pagination' in value:
    page = value.get('pagination') if isinstance(value, dict) else None
    if not isinstance(page, dict) or page.get('hasNextPage') is not False or 'nextCursor' not in page or page['nextCursor'] is not None:
        raise SystemExit('incomplete pod listing; absence is unproven')
if sys.argv[2] == 'byname':
    print(' '.join(p['id'] for p in pods if p.get('name') == sys.argv[3]))
else:
    print('yes' if any(p['id'] == sys.argv[3] for p in pods) else 'no')
PODS
}
# api METHOD URL OUTFILE: prints the HTTP code. REST first; when REST is unreachable the copy of
# tools/runpod_graphql.py beside this script answers through GraphQL with the same REST-shaped body.
api() {
    rc=0
    c=$(curl -K "$D/curlrc" --connect-timeout 10 --max-time 30 -o "$3" -w '%{http_code}' -X "$1" "$2" 2>>"$D/deadman.log") || rc=$?
    [ "$rc" = 0 ] || c=000
    if [ -f "$D/runpod_graphql.py" ] && python3 "$D/runpod_graphql.py" decide "$1" "$c" "$rc" "$2" 2>>"$D/deadman.log"; then
        c=$(python3 "$D/runpod_graphql.py" --curlrc "$D/curlrc" rest "$1" "$2" "$3" 2>>"$D/deadman.log") || c=000
        echo "$(date -u +%FT%TZ) REST unreachable (curl exit $rc); $1 $2 through GraphQL -> $c" >> "$D/deadman.log"
    fi
    printf '%s' "$c"
}
ids=""
[ -s "$D/pod_id.txt" ] && ids="$(cat "$D/pod_id.txt")"
attempt=0
while [ "$attempt" -lt 8 ]; do
    attempt=$((attempt + 1))
    code=$(api GET "@RP@/pods" "$D/pods.json")
    case "$code" in 2*) ;; *) sleep 15; continue ;; esac
    matched=$(read_pods byname "@NAME@" 2>>"$D/deadman.log") || {
        # A partial listing cannot locate an unknown create or prove absence.
        # A retained owned ID can still be deleted; verification remains owed.
        [ -n "$ids" ] || { sleep 15; continue; }
        matched=""
    }
    [ -n "$ids" ] || ids="$matched"
    if [ -z "$ids" ]; then
        echo "$(date -u +%FT%TZ) no matching pod in valid listing after deadman deadline" >> "$D/deadman.log"
        rm -f "$D/curlrc"
        exit 0
    fi
    gone=1
    for id in $ids; do
        listed=$(read_pods hasid "$id" 2>>"$D/deadman.log") || listed=unknown
        state_code=$(api GET "@RP@/pods/$id" "$D/pod.json")
        state=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("status") or d.get("desiredStatus", ""))' "$D/pod.json" 2>/dev/null) || state=unknown
        if [ "$listed" = no ] && { [ "$state_code" = 404 ] || { [ "$state_code" = 200 ] && [ "$state" = TERMINATED ]; }; }; then
            continue
        fi
        gone=0
        for u in "@RP@/pods/$id" "@RPV2@/pods/$id"; do
            c=$(api DELETE "$u" "$D/delete.json")
            echo "$(date -u +%FT%TZ) DELETE $u -> $c" >> "$D/deadman.log"
            case "$c" in 2*|404) break ;; esac
        done
    done
    if [ "$gone" = 1 ]; then
        echo "$(date -u +%FT%TZ) termination VERIFIED" >> "$D/deadman.log"
        rm -f "$D/curlrc"
        exit 0
    fi
    sleep 15
done
echo "$(date -u +%FT%TZ) TEARDOWN UNCONFIRMED after bounded retries; credential retained for recovery" >> "$D/deadman.log"
exit 1
DM_EOF
    _fallback=$RP_V2; [ "$RP" != "$RP_V2" ] || _fallback=$RP_V1
    sed -i.bak -e "s|@SECS@|$2|g" -e "s|@NAME@|$POD_NAME|g" -e "s|@RP@|$RP|g" -e "s|@RPV2@|$_fallback|g" -e "s|@API@|$RP_API_VERSION|g" "$1/deadman.sh"
    rm -f "$1/deadman.sh.bak"
    if grep -q '@[A-Z0-9]*@' "$1/deadman.sh"; then return 1; fi
    sh -n "$1/deadman.sh"
}

# with_timeout SECONDS COMMAND...: the Mac has no `timeout`. perl's alarm
# survives exec, so the command itself is SIGALRM'd at the deadline (exit 142).
# 2026-09-22: a source upload over ssh stalled for 14 minutes with no bound.
with_timeout() {
    _secs=$1; shift
    perl -e 'alarm shift @ARGV; exec @ARGV or exit 127' "$_secs" "$@"
}

# pod_pip_conf_script: prints the shell a pod bring-up runs ON the pod to write
# /root/.config/pip/pip.conf with `extra-index-url = https://download.pytorch.org/whl/cu<NN>`, NN the CUDA
# version nvidia-smi reports (12.8 -> cu128). On RunPod files.pythonhosted.org ran at kB/s (160 kB/s in 0.8.66
# run i, 2026-11-08) and the PyTorch CDN at 85-140 MB/s, so torch and its CUDA wheels come from the CDN. The
# extra index ONLY ADDS A SOURCE: PyPI stays the index, every requirement and pin is unchanged, and a package the
# CDN does not carry still comes from PyPI. No nvidia-smi (an AMD pod) writes nothing. MOJOLEARN_POD_PIP_DIR on
# the pod moves the file (tests only). Always exits 0: a missing pip.conf only costs download time.
pod_pip_conf_script() {
    cat <<'PIPCONF_EOF'
_pipd=${MOJOLEARN_POD_PIP_DIR:-/root/.config/pip}
_cu=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1\2/p' | head -1)
if [ -n "$_cu" ] && mkdir -p "$_pipd" && printf '[global]\nextra-index-url = https://download.pytorch.org/whl/cu%s\n' "$_cu" > "$_pipd/pip.conf"; then
    echo "POD_PIP_CONF cu$_cu $_pipd/pip.conf"
else
    echo "POD_PIP_CONF none (no CUDA version from nvidia-smi)"
fi
true
PIPCONF_EOF
}
