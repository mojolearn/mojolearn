"""Offline fixtures for the RunPod GraphQL fallback (tools/runpod_graphql.py and its callers).

No network, no key, no pod: provider answers come from a stub `curl` on PATH (REST hosts unreachable, GraphQL
answered from a state file) or from a monkeypatched post().
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import runpod_graphql as g  # noqa: E402

SENTINEL = "credential-sentinel-do-not-print"


# ---------------------------------------------------------------------------------------------------------------
# the fallback decision
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method,code,curl_exit,want", [
    ("GET", "000", 6, True), ("GET", "530", 0, True), ("GET", "503", 0, True), ("GET", "000", 28, True),
    ("GET", "200", 0, False), ("GET", "404", 0, False), ("GET", "401", 0, False),
    ("DELETE", "000", 6, True), ("DELETE", "502", 0, True), ("DELETE", "404", 0, False), ("DELETE", "204", 0, False),
    # a create falls back only when REST provably never got it
    ("POST", "000", 6, True), ("POST", "000", 7, True), ("POST", "530", 0, True),
    ("POST", "000", 28, False), ("POST", "502", 0, False), ("POST", "503", 0, False), ("POST", "504", 0, False),
    ("POST", "422", 0, False), ("POST", "201", 0, False),
    ("PATCH", "000", 6, False),
])
def test_decide(method, code, curl_exit, want):
    assert g.decide(method, code, curl_exit, "https://rest.runpod.io/v1/pods", mode="auto") is want


def test_decide_modes_and_hosts():
    assert g.decide("GET", "000", 6, "https://rest.runpod.io/v1/pods", mode="rest") is False
    assert g.decide("POST", "200", 0, "https://api.runpod.io/v2/pods", mode="graphql") is True
    # a stand-in API is never answered by the real provider
    assert g.decide("GET", "000", 6, "http://127.0.0.1:8080/rp/pods", mode="auto") is False
    assert g.decide("GET", "000", 6, "https://invalid.test/v1/pods", mode="auto") is False
    assert g.decide("GET", "000", 6, "https://evilrunpod.io/v1/pods", mode="auto") is False
    with pytest.raises(g.Refused):
        g.decide("GET", "000", 6, None, mode="sometimes")


@pytest.mark.parametrize("method,url,want", [
    ("GET", "https://rest.runpod.io/v1/pods", ("list", None)),
    ("GET", "https://api.runpod.io/v2/pods/", ("list", None)),
    ("GET", "https://api.runpod.io/v2/pods/abc123", ("get", "abc123")),
    ("POST", "https://rest.runpod.io/v1/pods", ("create", None)),
    ("DELETE", "https://rest.runpod.io/v1/pods/abc123", ("delete", "abc123")),
    ("DELETE", "/v1/pods/abc123", ("delete", "abc123")),
])
def test_route(method, url, want):
    assert g.route(method, url) == want


@pytest.mark.parametrize("method,url", [
    ("GET", "https://api.runpod.io/v2/catalog/cpus"), ("POST", "https://api.runpod.io/v2/pods/abc/stop"),
    ("DELETE", "https://api.runpod.io/v2/pods"), ("PATCH", "https://api.runpod.io/v2/pods/abc"),
    ("GET", "https://api.runpod.io/v2/pods/a%22b"),
])
def test_route_refuses_what_has_no_equivalent(method, url):
    with pytest.raises(g.Refused):
        g.route(method, url)


# ---------------------------------------------------------------------------------------------------------------
# the create mapping
# ---------------------------------------------------------------------------------------------------------------
def test_v2_gpu_body_maps_field_by_field():
    mutation, inputs = g.map_create({"name": "mojolearn-dev-nvc1", "image": "img:1", "cloud": "SECURE", "disk": 80,
                                     "startSsh": True, "ports": ["22/tcp"],
                                     "gpu": {"id": "NVIDIA L40S", "count": 2, "minCudaVersion": "13.0",
                                             "minVcpuCountPerGpu": 8}})
    assert mutation == "podFindAndDeployOnDemand"
    assert inputs == [{"cloudType": g.Enum("SECURE"), "name": "mojolearn-dev-nvc1", "imageName": "img:1",
                       "containerDiskInGb": 80, "ports": "22/tcp", "startSsh": True, "supportPublicIp": True,
                       "gpuTypeId": "NVIDIA L40S", "gpuCount": 2, "volumeInGb": 0, "minCudaVersion": "13.0",
                       "minVcpuCount": 16}]
    doc = g.document("create", mutation=mutation, inp=inputs[0])
    assert doc.startswith("mutation { podFindAndDeployOnDemand(input: {cloudType: SECURE, ")
    assert 'gpuTypeId: "NVIDIA L40S"' in doc and "minVcpuCount: 16" in doc and "startSsh: true" in doc


def test_v2_gpu_allowed_cuda_versions():
    _, (inp,) = g.map_create({"name": "n", "image": "i", "disk": 10, "startSsh": True,
                              "gpu": {"id": "NVIDIA L4", "count": 1, "allowedCudaVersions": ["13.0", "13.2"]}})
    assert inp["allowedCudaVersions"] == ["13.0", "13.2"] and "minCudaVersion" not in inp


def test_v2_cpu_body_maps_to_instance_id():
    mutation, inputs = g.map_create({"name": "mojolearn-dev-cpc1", "image": "runpod/base:1.3.1-ubuntu2204",
                                     "cloud": "SECURE", "disk": 100, "startSsh": True, "ports": ["22/tcp"],
                                     "cpu": {"id": "cpu5c", "vcpuCount": 32}})
    assert mutation == "deployCpuPod"
    assert inputs[0]["instanceId"] == "cpu5c-32-64"
    assert "vcpuCount" not in inputs[0] and "gpuTypeId" not in inputs[0]
    assert g.map_create({"name": "n", "image": "i", "disk": 1, "startSsh": True,
                         "cpu": {"id": "cpu3m", "vcpuCount": 4}})[1][0]["instanceId"] == "cpu3m-4-32"


def test_v1_bodies_keep_their_ordered_alternatives():
    mutation, inputs = g.map_create({"name": "mojolearn-cpu-x", "imageName": "runpod/base:1.3.1-ubuntu2204",
                                     "computeType": "CPU", "cpuFlavorIds": ["cpu3c", "cpu5c"], "vcpuCount": 8,
                                     "containerDiskInGb": 40, "volumeInGb": 0, "ports": ["22/tcp"],
                                     "supportPublicIp": True, "cloudType": "SECURE"})
    assert mutation == "deployCpuPod" and [i["instanceId"] for i in inputs] == ["cpu3c-8-16", "cpu5c-8-16"]
    mutation, inputs = g.map_create({"name": "mojolearn-smoke", "imageName": "img", "gpuTypeIds": ["NVIDIA L4",
                                     "NVIDIA L40S"], "gpuCount": 1, "cloudType": "COMMUNITY", "containerDiskInGb": 30,
                                     "volumeInGb": 0, "ports": ["22/tcp"], "supportPublicIp": True,
                                     "interruptible": False, "allowedCudaVersions": ["13.0"], "minVCPUPerGPU": 4})
    assert mutation == "podFindAndDeployOnDemand"
    assert [i["gpuTypeId"] for i in inputs] == ["NVIDIA L4", "NVIDIA L40S"]
    assert all(i["cloudType"] == g.Enum("COMMUNITY") and i["minVcpuCount"] == 4 for i in inputs)


def test_env_maps_to_key_value_list():
    _, (inp,) = g.map_create({"name": "n", "image": "i", "disk": 1, "startSsh": True, "env": {"A_B": "x y"},
                              "gpu": {"id": "NVIDIA L4", "count": 1}})
    assert inp["env"] == [{"key": "A_B", "value": "x y"}]
    assert 'env: [{key: "A_B", value: "x y"}]' in g.document("create", mutation="podFindAndDeployOnDemand", inp=inp)


@pytest.mark.parametrize("body,why", [
    ({"name": "n", "imageName": "rocm/dev-ubuntu-22.04", "gpuTypeIds": ["AMD Instinct MI300X OAM"],
      "containerDiskInGb": 30, "dockerEntrypoint": ["/bin/bash", "-lc"], "dockerStartCmd": ["x"]}, "dockerEntrypoint"),
    ({"name": "n", "imageName": "i", "gpuTypeIds": ["NVIDIA L4"], "containerDiskInGb": 30, "interruptible": True},
     "interruptible"),
    ({"name": "n", "imageName": "i", "gpuTypeIds": ["NVIDIA L4"], "containerDiskInGb": 30, "templateId": "t"},
     "templateId"),
    ({"name": "n", "imageName": "i", "gpuTypeIds": ["NVIDIA L4"], "containerDiskInGb": 30, "volumeInGb": 20},
     "volumeInGb"),
    ({"name": "n", "image": "i", "disk": 1, "startSsh": True, "gpu": {"id": "NVIDIA L4", "count": 1},
      "cpu": {"id": "cpu5c", "vcpuCount": 2}}, "exactly one"),
    ({"name": "n", "image": "i", "disk": 1, "startSsh": True, "queue": {}, "gpu": {"id": "NVIDIA L4"}}, "queue"),
    ({"name": "n", "image": "i", "disk": 1, "startSsh": False, "gpu": {"id": "NVIDIA L4"}}, "startSsh"),
    ({"name": "n", "image": "macos-sonoma", "disk": 1, "startSsh": True, "cpu": {"id": "cpu5c", "vcpuCount": 2}},
     "Apple"),
    ({"name": "n", "image": "i", "disk": 1, "startSsh": True, "cpu": {"id": "mac-m2", "vcpuCount": 2}}, "flavor"),
    ({"name": "n", "image": "i", "disk": 1, "startSsh": True, "gpu": {"id": "Apple M2 Ultra", "count": 1}}, "GPU id"),
    ({"name": "n", "image": "i", "disk": 1, "startSsh": True, "gpu": {"id": "NVIDIA L4", "count": 1,
      "minCudaVersion": "13.0", "allowedCudaVersions": ["13.0"]}}, "not both"),
    ({"name": "n", "image": "i", "disk": 0, "startSsh": True, "gpu": {"id": "NVIDIA L4"}}, "disk"),
    ({"name": "n", "image": "i", "disk": 1, "startSsh": True, "cloud": "ALL", "gpu": {"id": "NVIDIA L4"}}, "cloud"),
])
def test_refusals_name_the_field_and_send_nothing(body, why):
    with pytest.raises(g.Refused, match=why):
        g.map_create(body)


def test_literals_cannot_be_injected():
    _, (inp,) = g.map_create({"name": 'x") { id } }', "image": "i", "disk": 1, "startSsh": True,
                              "gpu": {"id": "NVIDIA L4", "count": 1}})
    doc = g.document("create", mutation="podFindAndDeployOnDemand", inp=inp)
    assert 'name: "x\\") { id } }"' in doc
    assert g.document("get", "abc") == g.document("get", "abc")
    with pytest.raises(g.Refused):
        g.Enum('SECURE) { id }')


# ---------------------------------------------------------------------------------------------------------------
# GraphQL answers -> REST-shaped answers
# ---------------------------------------------------------------------------------------------------------------
LIVE = {"id": "pod123", "name": "mojolearn-dev-nvc1", "desiredStatus": "RUNNING", "costPerHr": 0.86,
        "imageName": "img", "machine": {"podHostId": "pod123-abc"},
        "runtime": {"uptimeInSeconds": 5, "ports": [
            {"ip": "10.0.0.1", "isIpPublic": False, "privatePort": 22, "publicPort": 22, "type": "tcp"},
            {"ip": "203.0.113.7", "isIpPublic": True, "privatePort": 22, "publicPort": 40022, "type": "tcp"},
            {"ip": "203.0.113.7", "isIpPublic": True, "privatePort": 8888, "publicPort": 0, "type": "http"}]}}


def test_rest_pod_carries_v1_and_v2_fields():
    p = g.rest_pod(LIVE)
    assert p["status"] == p["desiredStatus"] == "RUNNING" and p["cost"] == p["costPerHr"] == 0.86
    assert p["ssh"] == {"direct": {"host": "203.0.113.7", "port": 40022, "username": "root"}}
    assert p["publicIp"] == "203.0.113.7" and p["portMappings"] == {"22": 40022}
    assert "ssh" not in g.rest_pod({"id": "p", "runtime": None})


def answers(monkeypatch, *replies):
    calls = []
    queue = list(replies)

    def post(doc, curlrc=None, timeout=60):
        calls.append(doc)
        return queue.pop(0)
    monkeypatch.setattr(g, "post", post)
    return calls


def test_list_is_complete_and_valid(monkeypatch):
    answers(monkeypatch, ("200", {"data": {"myself": {"pods": [LIVE]}}}))
    code, body = g.rest("GET", "https://rest.runpod.io/v1/pods")
    assert code == "200" and body["pagination"] == {"hasNextPage": False, "nextCursor": None}
    assert [p["id"] for p in body["pods"]] == ["pod123"]


@pytest.mark.parametrize("reply,code", [
    (("200", {"errors": [{"message": "boom"}], "data": None}), "502"),
    (("200", {"data": {"myself": {"pods": None}}}), "502"),
    (("000", None), "000"), (("503", None), "503"), (("401", {"errors": []}), "401"),
])
def test_list_failures_are_never_a_valid_listing(monkeypatch, reply, code):
    answers(monkeypatch, reply)
    assert g.rest("GET", "https://api.runpod.io/v2/pods")[0] == code


def test_get_null_is_404_and_errors_are_not(monkeypatch):
    answers(monkeypatch, ("200", {"data": {"pod": None}}), ("200", {"data": {"pod": None}, "errors": [{"message": "x"}]}),
            ("200", {"data": {"pod": LIVE}}))
    assert g.rest("GET", "https://api.runpod.io/v2/pods/pod123")[0] == "404"
    assert g.rest("GET", "https://api.runpod.io/v2/pods/pod123")[0] == "502"
    code, body = g.rest("GET", "https://api.runpod.io/v2/pods/pod123")
    assert code == "200" and body["ssh"]["direct"]["port"] == 40022


def test_delete(monkeypatch):
    calls = answers(monkeypatch, ("200", {"data": {"podTerminate": None}}),
                    ("200", {"data": {"podTerminate": None}, "errors": [{"message": "Pod not found"}]}),
                    ("200", {"data": {"podTerminate": None}, "errors": [{"message": "internal"}]}), ("000", None))
    assert g.rest("DELETE", "https://rest.runpod.io/v1/pods/pod123")[0] == "200"
    assert calls[0] == 'mutation { podTerminate(input: {podId: "pod123"}) }'
    assert g.rest("DELETE", "https://rest.runpod.io/v1/pods/pod123")[0] == "404"
    assert g.rest("DELETE", "https://rest.runpod.io/v1/pods/pod123")[0] == "502"
    assert g.rest("DELETE", "https://rest.runpod.io/v1/pods/pod123")[0] == "000"


V1_CPU = {"name": "mojolearn-cpu-x", "imageName": "runpod/base:1.3.1-ubuntu2204", "computeType": "CPU",
          "cpuFlavorIds": ["cpu3c", "cpu5c"], "vcpuCount": 8, "containerDiskInGb": 40, "volumeInGb": 0,
          "ports": ["22/tcp"], "supportPublicIp": True, "cloudType": "SECURE"}
STOCK = {"errors": [{"message": "There are no longer any instances available with the requested specifications."}],
         "data": {"deployCpuPod": None}}


def test_create_advances_only_after_proven_no_stock(monkeypatch):
    calls = answers(monkeypatch, ("200", STOCK), ("200", {"data": {"deployCpuPod": {"id": "pod9", "name": "n",
                                                                                     "desiredStatus": "RUNNING",
                                                                                     "costPerHr": 0.5}}}))
    code, body = g.rest("POST", "https://rest.runpod.io/v1/pods", V1_CPU)
    assert code == "201" and body["id"] == "pod9" and body["cpu"] == {"id": "cpu5c", "vcpuCount": 8, "memory": 16}
    assert 'instanceId: "cpu3c-8-16"' in calls[0] and 'instanceId: "cpu5c-8-16"' in calls[1]


def test_create_last_stock_refusal_is_a_4xx_with_the_provider_text(monkeypatch):
    answers(monkeypatch, ("200", STOCK), ("200", STOCK))
    code, body = g.rest("POST", "https://rest.runpod.io/v1/pods", V1_CPU)
    assert code == "400" and "no longer any instances" in body["error"]


@pytest.mark.parametrize("reply,code", [
    (("200", {"errors": [{"message": "Something went wrong"}], "data": {"deployCpuPod": None}}), "502"),
    (("000", None), "000"), (("504", None), "504"), (("200", None), "502"),
    (("400", {"errors": [{"message": "bad", "extensions": {"code": "GRAPHQL_VALIDATION_FAILED"}}]}), "400"),
])
def test_create_uncertainty_is_never_a_clean_refusal(monkeypatch, reply, code):
    calls = answers(monkeypatch, reply)
    assert g.rest("POST", "https://rest.runpod.io/v1/pods", V1_CPU)[0] == code
    assert len(calls) == 1  # never a second create on uncertainty


def test_cli_refusal_writes_a_4xx_body_and_sends_nothing(tmp_path, monkeypatch):
    calls = answers(monkeypatch)
    body = tmp_path / "b.json"
    body.write_text(json.dumps(dict(V1_CPU, dockerEntrypoint=["/bin/bash", "-lc"], dockerStartCmd=["x"])))
    out = tmp_path / "o.json"
    assert g.main(["rest", "POST", "https://rest.runpod.io/v1/pods", str(out), str(body)]) == 0
    assert "dockerEntrypoint" in json.loads(out.read_text())["error"] and not calls


# ---------------------------------------------------------------------------------------------------------------
# the shell callers, against a stub curl: REST unreachable, GraphQL answering
# ---------------------------------------------------------------------------------------------------------------
CURL = r'''#!/usr/bin/env python3
import json, os, pathlib, sys
args = sys.argv[1:]
log = pathlib.Path(os.environ['CURL_LOG'])
with log.open('a') as f:
    f.write(json.dumps(args) + '\n')
url = [a for a in args if a.startswith('http')][-1]
def opt(name):
    return args[args.index(name) + 1] if name in args else None
out, fmt = opt('-o'), opt('-w') or ''
state = pathlib.Path(os.environ['STATE_FILE'])
if 'graphql' not in url:
    if os.environ.get('REST') == '503':
        body, code = '{}', '503'
    else:
        sys.stdout.write(fmt.replace('%{http_code}', '000')); sys.exit(6)
else:
    data = opt('--data-binary') or ''
    if data.startswith('@'):
        data = pathlib.Path(data[1:]).read_text()
    q = json.loads(data)['query']
    live = not state.exists()
    pod = {'id': 'pod123', 'name': 'fixture', 'desiredStatus': 'RUNNING', 'costPerHr': 0.5,
           'runtime': {'ports': [{'ip': '203.0.113.7', 'isIpPublic': True, 'privatePort': 22, 'publicPort': 40022,
                                  'type': 'tcp'}]}}
    if 'podTerminate' in q:
        state.write_text('deleted'); d = {'data': {'podTerminate': None}}
    elif 'myself' in q:
        d = {'data': {'myself': {'pods': [pod] if live else []}}}
    elif 'pod(input' in q:
        d = {'data': {'pod': pod if live else None}}
    elif 'deployCpuPod' in q:
        d = {'data': {'deployCpuPod': {'id': 'pod123', 'name': 'fixture', 'desiredStatus': 'RUNNING', 'costPerHr': 0.5}}}
    else:
        d = {'errors': [{'message': 'unexpected'}]}
    body, code = json.dumps(d), '200'
if out == '-':
    sys.stdout.write(body)
elif out:
    pathlib.Path(out).write_text(body)
sys.stdout.write(fmt.replace('%{http_code}', code).replace('\\n', '\n'))
'''


def stub_env(tmp_path, **extra):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    for name, source in [("curl", CURL), ("sleep", "#!/bin/sh\nexit 0\n")]:
        path = binaries / name
        path.write_text(source)
        path.chmod(0o755)
    config = tmp_path / "curlrc"
    config.write_text(f'header = "Authorization: Bearer {SENTINEL}"\n')
    env = {**os.environ, "PATH": str(binaries) + os.pathsep + os.environ["PATH"], "TMPD": str(tmp_path),
           "CURLRC": str(config), "POD_NAME": "fixture", "LIB": str(ROOT / "tools/runpod_pod_lib.sh"),
           "CURL_LOG": str(tmp_path / "curl.log"), "STATE_FILE": str(tmp_path / "deleted")}
    env.pop("MOJOLEARN_RUNPOD_VIA", None)
    env.update(extra)
    return env


def bash(env, script):
    return subprocess.run(["bash", "-c", 'source "$LIB"; ' + script], env=env, capture_output=True, text=True,
                          timeout=60)


def no_key_in_argv(env):
    assert SENTINEL not in Path(env["CURL_LOG"]).read_text()


def test_lib_list_get_delete_verify_through_graphql(tmp_path):
    env = stub_env(tmp_path)
    r = bash(env, 'rp_call GET "$RP/pods"; echo "code=$RP_CODE via=$RP_VIA valid=$(rp_py listingvalid) '
                  'byname=$(rp_py byname fixture)"; rp_call GET "$RP/pods/pod123"; echo "ssh=$(rp_py ssh)"; '
                  'delete_pod pod123; verify_gone pod123')
    assert r.returncode == 0, r.stdout + r.stderr
    assert "code=200 via=graphql valid=yes byname=pod123" in r.stdout
    assert "ssh=-p 40022 root@203.0.113.7" in r.stdout
    assert "VERIFIED: pod123 is gone" in r.stdout
    no_key_in_argv(env)


def test_lib_v2_reader_accepts_the_graphql_listing(tmp_path):
    env = stub_env(tmp_path, RP="https://api.runpod.io/v2", RP_API_VERSION="2")
    r = bash(env, 'rp_call GET "$RP/pods/pod123"; echo "ssh=$(rp_py ssh) cost=$(rp_py cost) st=$(rp_py status)"')
    assert "ssh=-p 40022 root@203.0.113.7 cost=0.5 st=RUNNING" in r.stdout, r.stdout + r.stderr


def test_lib_create_falls_back_only_when_rest_never_got_it(tmp_path):
    env = stub_env(tmp_path)
    (tmp_path / "create.json").write_text(json.dumps(V1_CPU))
    r = bash(env, 'rp_call POST "$RP/pods" "$TMPD/create.json"; echo "code=$RP_CODE via=$RP_VIA id=$(rp_py id)"')
    assert "code=201 via=graphql id=pod123" in r.stdout, r.stdout + r.stderr
    (tmp_path / "x").mkdir()
    env = stub_env(tmp_path / "x", REST="503")
    (tmp_path / "x" / "create.json").write_text(json.dumps(V1_CPU))
    r = bash(env, 'rp_call POST "$RP/pods" "$TMPD/create.json"; echo "code=$RP_CODE via=$RP_VIA"')
    assert "code=503 via=rest" in r.stdout, r.stdout + r.stderr
    assert "graphql" not in Path(env["CURL_LOG"]).read_text()


def test_lib_rest_mode_and_stand_in_hosts_never_reach_graphql(tmp_path):
    env = stub_env(tmp_path, MOJOLEARN_RUNPOD_VIA="rest")
    r = bash(env, 'rp_call GET "$RP/pods"; echo "code=$RP_CODE"')
    assert "code=000" in r.stdout
    (tmp_path / "y").mkdir()
    env = stub_env(tmp_path / "y", RP="https://invalid.test/v1")
    r = bash(env, 'rp_call GET "$RP/pods"; echo "code=$RP_CODE"')
    assert "code=000" in r.stdout
    assert "graphql" not in Path(env["CURL_LOG"]).read_text()


def test_lib_deadman_tears_down_through_graphql(tmp_path):
    env = stub_env(tmp_path)
    guard = tmp_path / "guard"
    env["GUARD"] = str(guard)
    r = bash(env, 'write_deadman "$GUARD" 0')
    assert r.returncode == 0, r.stderr
    assert (guard / "runpod_graphql.py").is_file()
    (guard / "pod_id.txt").write_text("pod123\n")
    r = subprocess.run(["sh", str(guard / "deadman.sh")], env=env, capture_output=True, text=True, timeout=60)
    log = (guard / "deadman.log").read_text()
    assert r.returncode == 0, log
    assert "through GraphQL" in log and "termination VERIFIED" in log
    assert not (guard / "curlrc").exists()
    no_key_in_argv(env)


def test_pod_token_check_is_plain_sh_and_names_the_pod(tmp_path):
    env = stub_env(tmp_path, RP="https://api.runpod.io/v2")
    r = bash(env, "pod_token_check_cmd pod123")
    assert r.returncode == 0
    subprocess.run(["sh", "-n"], input=r.stdout, text=True, check=True)
    assert "podTerminate" not in r.stdout and '{podId: \\"pod123\\"}' in r.stdout
    assert bash(env, "pod_token_check_cmd 'a b'").returncode != 0


def test_on_pod_watchdog_and_queue_lease_have_the_graphql_terminate():
    guard = (ROOT / "tools/runpod_guard.sh").read_text()
    assert "podTerminate(input: {podId:" in guard and "https://api.runpod.io/graphql" in guard
    queue = (ROOT / "tools/gpu_queue_box.sh").read_text()
    assert "podTerminate(input: {podId:" in queue and "GRAPHQL_URL=https://api.runpod.io/graphql" in queue
    subprocess.run(["bash", "-n", str(ROOT / "tools/gpu_queue_box.sh")], check=True)
    subprocess.run(["sh", "-n", str(ROOT / "tools/runpod_guard.sh")], check=True)
