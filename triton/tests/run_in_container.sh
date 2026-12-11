#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# triton/tests/run_in_container.sh: THE BACKEND'S TEST PLAN, run inside the official Triton container on the CPU box
# (the orchestrator runs it; triton/README.md "Test plan"). It builds the backend against the core library the box
# built, makes a small fitted model with the core itself (make_model.c), serves it, and checks, over the HTTP/REST v2
# protocol:
#   1. one request (one row) answers the core's own label;
#   2. one batched request (four rows) answers the core's four labels;
#   3. a refused request (two features for a model fitted on three) answers HTTP 400 with the core's text, which
#      begins "ValueError:" (the backend checks nothing of its own: the config's dims are [ -1 ]);
#   4. concurrent requests: $(nproc) clients at once, CONCURRENT_REQUESTS requests in all, against $(nproc) instances
#      under the dynamic batcher, each answer equal to the core's label for its row, the server alive after them.
# Before them: the glibc check (the box-built core against this container's glibc, below) and the build. Exit 0 only
# when every check passed ("passed 7 failed 0"); a failed step the later checks need stops the plan with its words in
# the summary. Everything is written under $OUT; the summary is $OUT/summary.txt.
#
# PARALLEL PLAN: the server runs $(nproc) KIND_CPU instances (each its own state; the core admits one caller's split to
# its pool at a time and runs the others in their own threads), the clients run $(nproc) at once (xargs -P). The busy
# cores are sampled during the concurrent phase into $OUT/top.txt; report "busy cores of total" from it.
#
# Host side (the CPU box), with the core built by tools/ops/capi_build.sh:
#   docker run --rm --shm-size=1g \
#     -v "$REPO":/repo:ro -v "$CORE_LIB_DIR":/mojolearn/lib:ro -v "$MOJO_RUNTIME_DIR":/mojolearn/runtime:ro \
#     -v "$OUT_DIR":/out nvcr.io/nvidia/tritonserver:24.12-py3 bash /repo/triton/tests/run_in_container.sh
#   (CORE_LIB_DIR: the directory of libmojolearn_core.so; MOJO_RUNTIME_DIR: the directory of libKGENCompilerRTShared.so
#    and libAsyncRTMojoBindings.so, <repo>/.pixi/envs/default/lib on the box)
set -euo pipefail

REPO=${REPO:-/repo}
CORE_LIB_DIR=${CORE_LIB_DIR:-/mojolearn/lib}
MOJO_RUNTIME_DIR=${MOJO_RUNTIME_DIR:-/mojolearn/runtime}
OUT=${OUT:-/out}
WORK=${WORK:-/tmp/mojolearn-triton}
TRITON_REPO_TAG=${TRITON_REPO_TAG:-r24.12}
CONCURRENT_REQUESTS=${CONCURRENT_REQUESTS:-512}
CORES=$(nproc)
mkdir -p "$OUT" "$WORK"
SUMMARY="$OUT/summary.txt"
: > "$SUMMARY"
pass=0
fail=0
check() {  # check <name> <ok 0/1> <detail>
  if [ "$2" = 0 ]; then
    pass=$((pass + 1)); echo "PASS $1: $3" | tee -a "$SUMMARY"
  else
    fail=$((fail + 1)); echo "FAIL $1: $3" | tee -a "$SUMMARY"
  fi
}

stop() {  # stop <name> <detail>: a step that the later checks need failed: record it and end with the summary
  check "$1" 1 "$2"
  echo "passed $pass failed $fail" | tee -a "$SUMMARY"
  exit 1
}

echo "== tools" | tee -a "$SUMMARY"
apt-get update > "$OUT/apt.log" 2>&1 || stop "apt-get update" "see apt.log"
apt-get install -y --no-install-recommends cmake g++ git rapidjson-dev jq curl procps binutils >> "$OUT/apt.log" 2>&1 \
  || stop "apt-get install" "see apt.log"
echo "cores $CORES" | tee -a "$SUMMARY"

# THE GLIBC DOUBT: libmojolearn_core and the Mojo runtime libraries were built on the box, the backend runs on this
# container's glibc. The newest GLIBC_x.y symbol version the libraries need (objdump -T) is compared with this
# container's glibc (ldd --version), and the loader's own answer is read (ldd on the core: "not found" or "version
# `GLIBC_x.y' not found"). A library that needs a newer glibc than the container has stops the plan here, in those
# words, with both versions in summary.txt: build the core inside this container (or on a base of the same or an
# older glibc) and run again.
echo "== the core libraries against this container's glibc" | tee -a "$SUMMARY"
have=$(ldd --version 2> /dev/null | head -n 1 | grep -o '[0-9][0-9]*\.[0-9][0-9]*$' || echo unknown)
need=$(objdump -T "$CORE_LIB_DIR"/libmojolearn_core*.so "$MOJO_RUNTIME_DIR"/libKGENCompilerRTShared.so \
  "$MOJO_RUNTIME_DIR"/libAsyncRTMojoBindings.so 2> /dev/null | grep -o 'GLIBC_[0-9][0-9.]*' | sed 's/GLIBC_//' \
  | sort -uV | tail -n 1)
loader=$(ldd "$CORE_LIB_DIR/libmojolearn_core.so" 2>&1 | grep -E 'not found|GLIBC' | head -n 3 | tr '\n' ' ')
glibc_ok=0
if [ -z "$need" ] || [ "$have" = unknown ]; then
  glibc_ok=1
elif [ "$(printf '%s\n%s\n' "$need" "$have" | sort -V | tail -n 1)" != "$have" ]; then
  glibc_ok=1
fi
[ -n "$loader" ] && glibc_ok=1
glibc_detail="the libraries need glibc ${need:-unread} (objdump -T), this container has ${have}; loader: ${loader:-clean}"
if [ "$glibc_ok" != 0 ]; then
  stop "glibc" "$glibc_detail: build libmojolearn_core inside nvcr.io/nvidia/tritonserver:${TRITON_REPO_TAG#r}-py3 (or on a base whose glibc is not newer) and run again"
fi
check "glibc" 0 "$glibc_detail"

echo "== build the backend (Triton repositories at $TRITON_REPO_TAG)" | tee -a "$SUMMARY"
cmake -S "$REPO/triton" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DTRITON_REPO_TAG="$TRITON_REPO_TAG" \
  -DMOJOLEARN_CAPI_DIR="$REPO/src/capi" -DMOJOLEARN_LIB_DIR="$CORE_LIB_DIR" \
  -DMOJOLEARN_RUNTIME_LIB_DIR="$MOJO_RUNTIME_DIR" -DMOJOLEARN_LIB_NAME=mojolearn_core > "$OUT/cmake.log" 2>&1 \
  || stop "cmake configure" "$(grep -m 1 -A 3 'CMake Error' "$OUT/cmake.log" | tr '\n' ' ' | cut -c1-300)"
cmake --build "$WORK/build" -j"$CORES" > "$OUT/build.log" 2>&1 \
  || stop "build" "$(grep -m 1 -B 1 -A 4 'error' "$OUT/build.log" | tr '\n' ' ' | cut -c1-400)"
cmake --install "$WORK/build" --prefix /opt/tritonserver > "$OUT/install.log" 2>&1 || stop "install" "see install.log"
test -f /opt/tritonserver/backends/mojolearn/libtriton_mojolearn.so || stop "install" "no libtriton_mojolearn.so"
check "build" 0 "backends/mojolearn/libtriton_mojolearn.so built against Triton $TRITON_REPO_TAG"

echo "== the fixture: a KMeans fitted and saved by the core" | tee -a "$SUMMARY"
MODELS="$WORK/models"
mkdir -p "$MODELS/kmeans/1"
cc -O2 -std=c11 -I"$REPO/src/capi" "$REPO/triton/tests/make_model.c" -L"$CORE_LIB_DIR" -lmojolearn_core \
  -Wl,--disable-new-dtags -Wl,-rpath,"$CORE_LIB_DIR" -Wl,-rpath,"$MOJO_RUNTIME_DIR" -o "$WORK/make_model" \
  > "$OUT/make_model_build.log" 2>&1 || stop "fixture build" "$(head -n 3 "$OUT/make_model_build.log" | tr '\n' ' ')"
"$WORK/make_model" "$MODELS/kmeans/1/model.mojolearn" "$OUT/expected.txt" > "$OUT/make_model.log" 2>&1 \
  || stop "fixture" "$(tail -n 3 "$OUT/make_model.log" | tr '\n' ' ')"
tee -a "$SUMMARY" < "$OUT/make_model.log" > /dev/null
mapfile -t EXPECTED < "$OUT/expected.txt"
ROWS=('[0.1,0.1,0.1]' '[5.0,5.0,5.0]' '[0.4,0.2,0.3]' '[4.9,5.4,5.1]')   # make_model.c's test rows, in order

cat > "$MODELS/kmeans/config.pbtxt" <<EOF
name: "kmeans"
backend: "mojolearn"
max_batch_size: 64
input [ { name: "X" data_type: TYPE_FP32 dims: [ -1 ] } ]
output [ { name: "predict" data_type: TYPE_INT32 dims: [ 1 ] reshape: { shape: [ ] } } ]
parameters: { key: "method" value: { string_value: "predict" } }
parameters: { key: "model_file" value: { string_value: "model.mojolearn" } }
dynamic_batching { max_queue_delay_microseconds: 500 }
instance_group [ { kind: KIND_CPU count: $CORES } ]
EOF

echo "== serve" | tee -a "$SUMMARY"
tritonserver --model-repository="$MODELS" --log-verbose=0 > "$OUT/server.log" 2>&1 &
SERVER=$!
ready=1
for _ in $(seq 1 120); do
  if curl -sf localhost:8000/v2/health/ready > /dev/null; then ready=0; break; fi
  if ! kill -0 "$SERVER" 2> /dev/null; then break; fi
  sleep 1
done
check "server ready" "$ready" "tail of the log: $(tail -n 3 "$OUT/server.log" | tr '\n' ' ' | cut -c1-300)"
if [ "$ready" != 0 ]; then
  echo "passed $pass failed $fail" | tee -a "$SUMMARY"; exit 1
fi

infer() {  # infer <rows json> <n rows> <features> -> body in $OUT/<tag>.json, status on stdout
  local body="{\"inputs\":[{\"name\":\"X\",\"shape\":[$2,$3],\"datatype\":\"FP32\",\"data\":$1}]}"
  curl -s -o "$OUT/$4.json" -w '%{http_code}' -H 'Content-Type: application/json' -d "$body" \
    localhost:8000/v2/models/kmeans/infer
}

echo "== 1. one request" | tee -a "$SUMMARY"
code=$(infer "[${ROWS[0]}]" 1 3 one)
got=$(jq -c '.outputs[0].data' "$OUT/one.json" 2> /dev/null || echo none)
ok=0; { [ "$code" = 200 ] && [ "$got" = "[${EXPECTED[0]}]" ]; } || ok=1
check "one request" "$ok" "HTTP $code, answer $got, the core's [${EXPECTED[0]}]"

echo "== 2. one batched request (four rows)" | tee -a "$SUMMARY"
code=$(infer "[${ROWS[0]},${ROWS[1]},${ROWS[2]},${ROWS[3]}]" 4 3 batched)
got=$(jq -c '.outputs[0].data' "$OUT/batched.json" 2> /dev/null || echo none)
want="[${EXPECTED[0]},${EXPECTED[1]},${EXPECTED[2]},${EXPECTED[3]}]"
ok=0; { [ "$code" = 200 ] && [ "$got" = "$want" ]; } || ok=1
check "batched request" "$ok" "HTTP $code, answer $got, the core's $want"

echo "== 3. a refused request (two features)" | tee -a "$SUMMARY"
code=$(infer "[[0.1,0.2]]" 1 2 refused)
text=$(jq -r '.error' "$OUT/refused.json" 2> /dev/null || echo none)
ok=0; { [ "$code" = 400 ] && [[ "$text" == ValueError:* ]]; } || ok=1
check "refused request" "$ok" "HTTP $code, text: $(echo "$text" | cut -c1-200)"

echo "== 4. concurrent requests ($CONCURRENT_REQUESTS, $CORES at once)" | tee -a "$SUMMARY"
mkdir -p "$OUT/concurrent"
(top -b -d 1 -n 10 > "$OUT/top.txt" 2>&1 &)
one_concurrent() {  # one_concurrent <i>: row i % 4, its answer checked against the core's label
  local i=$1 r=$(( $1 % 4 ))
  local body="{\"inputs\":[{\"name\":\"X\",\"shape\":[1,3],\"datatype\":\"FP32\",\"data\":[${ROWS[$r]}]}]}"
  local code got
  code=$(curl -s -o "$OUT/concurrent/$i.json" -w '%{http_code}' -H 'Content-Type: application/json' -d "$body" \
    localhost:8000/v2/models/kmeans/infer)
  got=$(jq -c '.outputs[0].data' "$OUT/concurrent/$i.json" 2> /dev/null || echo none)
  if [ "$code" = 200 ] && [ "$got" = "[${EXPECTED[$r]}]" ]; then echo ok; else echo "bad $i HTTP $code $got"; fi
}
export -f one_concurrent
export OUT
export ROWS_0="${ROWS[0]}" ROWS_1="${ROWS[1]}" ROWS_2="${ROWS[2]}" ROWS_3="${ROWS[3]}"
export EXPECTED_0="${EXPECTED[0]}" EXPECTED_1="${EXPECTED[1]}" EXPECTED_2="${EXPECTED[2]}" EXPECTED_3="${EXPECTED[3]}"
seq 0 $((CONCURRENT_REQUESTS - 1)) | xargs -P "$CORES" -I{} bash -c \
  'ROWS=("$ROWS_0" "$ROWS_1" "$ROWS_2" "$ROWS_3"); EXPECTED=("$EXPECTED_0" "$EXPECTED_1" "$EXPECTED_2" "$EXPECTED_3"); one_concurrent {}' \
  > "$OUT/concurrent.txt" 2>&1 || true
oks=$(grep -c '^ok$' "$OUT/concurrent.txt" || true)
alive=1; kill -0 "$SERVER" 2> /dev/null && alive=0
ok=0; { [ "$oks" = "$CONCURRENT_REQUESTS" ] && [ "$alive" = 0 ]; } || ok=1
check "concurrent requests" "$ok" "$oks of $CONCURRENT_REQUESTS answered the core's labels; server alive: $([ $alive = 0 ] && echo yes || echo no); first bad: $(grep -m 1 -v '^ok$' "$OUT/concurrent.txt" | cut -c1-200)"
curl -s localhost:8002/metrics > "$OUT/metrics.txt" || true
echo "batch executions: $(grep -m 3 'nv_inference_exec_count\|nv_inference_count' "$OUT/metrics.txt" | tr '\n' ' ' | cut -c1-300)" \
  | tee -a "$SUMMARY"
echo "busy cores (top's last sample): $(grep -m 1 '^%Cpu' <(tac "$OUT/top.txt") | cut -c1-200) of $CORES" | tee -a "$SUMMARY"

kill "$SERVER" 2> /dev/null || true
wait "$SERVER" 2> /dev/null || true
echo "server errors: $(grep -c ' E[0-9]' "$OUT/server.log" || true)" | tee -a "$SUMMARY"
echo "passed $pass failed $fail" | tee -a "$SUMMARY"
[ "$fail" = 0 ]
