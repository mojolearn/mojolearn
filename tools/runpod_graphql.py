#!/usr/bin/env python3
"""RunPod pod operations through the GraphQL API when the REST API is unreachable.

The one shared fallback for every pod tool (tools/runpod_pod_lib.sh's rp_call and its Mac dead-man,
tools/nvidia_central.sh's watcher, tools/gpu_queue_box.sh's lease, tools/runpod_guard.sh,
tools/gemm_remote_leg.sh). It answers a REST call (METHOD + URL + optional JSON body) with an HTTP-like
status code and a REST-shaped body, so the callers' parsers, safety checks and teardown verification are
unchanged:

  GET    .../pods        query  myself { pods { ... } }            -> 200 {"pods": [...], "pagination": complete}
  GET    .../pods/<id>   query  pod(input: {podId})                -> 200 pod, or 404 when the API says null
  POST   .../pods        podFindAndDeployOnDemand (GPU) / deployCpuPod (CPU)          -> 201 pod
  DELETE .../pods/<id>   mutation podTerminate(input: {podId})                        -> 200 {}

Why (2026-12-04 ~00:40Z): rest.runpod.io stopped resolving (NXDOMAIN; Cloudflare 530 through api.runpod.io's
address) while https://api.runpod.io/graphql answered. Field names are RunPod's documented GraphQL API
(docs.runpod.io/sdks/graphql/manage-pods) and were checked against the live schema on 2026-12-03 by
validation-only probes (introspection is disabled; a document carrying an unknown top-level field is
rejected whole and never executes): PodFindAndDeployOnDemandInput has no interruptible, dockerEntrypoint,
dockerStartCmd or per-GPU vCPU field; deployCpuPodInput has no vcpuCount (the vCPU count is inside instanceId,
`<flavor>-<vcpu>-<memoryGB>`, runpod-python ctl_commands._cpu_config); podTerminate returns no fields;
pod(input) answers null for an unknown id.

When to fall back (decide()): GET and DELETE are idempotent, so any unreachable REST answer (curl failure,
HTTP 000, 5xx, Cloudflare 530) falls back. A create falls back only when the REST request provably never
reached RunPod (no DNS answer, no connection, Cloudflare 530 = origin unreachable): a timeout or a 502/503/504
after the request left may have created a pod, and a second create on that uncertainty is refused (the caller
keeps its dead-man armed and resolves by name, as before). 4xx is RunPod's answer and is never second-guessed.

Fields with no GraphQL equivalent are refused before any call, naming the field (nothing is created).
The key is never printed and never in an argv: curl reads it from --curlrc FILE (the callers' 0600 config) or,
without one, from a config on curl's stdin built from RUNPOD_API_KEY / ~/.mojolearn_runpod_key (mode 600).
No Apple machine can be named: GPU ids must be NVIDIA/AMD RunPod ids, CPU flavors RunPod Linux cpu3*/cpu5*,
and an Apple/macOS image is refused (AGENTS.md hard rule).

Serial by nature: one provider call per invocation (a create tries its alternatives in order, advancing only
after a proven no-stock refusal), so there is nothing to split across cores.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlparse

GRAPHQL = os.environ.get("MOJOLEARN_RUNPOD_GRAPHQL", "https://api.runpod.io/graphql")
KEY_FILE = os.environ.get("MOJOLEARN_RUNPOD_KEY_FILE", str(Path.home() / ".mojolearn_runpod_key"))
# curl exit codes that prove the request never left this machine: 6 could not resolve host, 7 could not connect
NOT_SENT_CURL = {6, 7}
# Cloudflare 530: the edge could not reach (or resolve) RunPod's origin, so the request reached no RunPod server
NOT_SENT_HTTP = {"530"}
# the provider's no-capacity wording (tools/dev_pod.sh's stock regex, the same refusal text)
STOCK = re.compile(r"no (gpu )?instances|no longer any instances available|currently available|out of stock"
                   r"|insufficient|not enough|no available|unavailable", re.I)
POD_ID = re.compile(r"[A-Za-z0-9_-]+")
CPU_FLAVOR = re.compile(r"cpu[35][cgm]")
CPU_CLASS_RAM = {"c": 2, "g": 4, "m": 8}  # GB a vCPU; RunPod cpuFlavors.ramMultiplier, live 2026-12-03
APPLE = re.compile(r"(?i)apple|macos|darwin|osx|\bmac\b|\bm[1-4] (pro|max|ultra)\b")
POD_FIELDS = ("id name desiredStatus costPerHr imageName gpuCount vcpuCount memoryInGb containerDiskInGb volumeInGb "
              "machineId lastStatusChange machine { podHostId gpuDisplayName } "
              "runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } }")
CREATE_FIELDS = "id name desiredStatus costPerHr imageName machineId"


class Refused(ValueError):
    """A request with no faithful GraphQL equivalent; nothing was sent."""


# --------------------------------------------------------------------------------------------------------------
# the fallback decision
# --------------------------------------------------------------------------------------------------------------
def decide(method, code, curl_exit=0, url=None, mode=None):
    """True when a REST call that answered `code` (curl exit `curl_exit`) should be retried through GraphQL.

    Only a call to RunPod's own REST hosts (*.runpod.io) falls back: a fixture or stand-in API (a test's local
    server) is never answered by the real provider.
    """
    mode = os.environ.get("MOJOLEARN_RUNPOD_VIA", "auto") if mode is None else mode
    if mode == "rest":
        return False
    if mode not in ("auto", "graphql"):
        raise Refused(f"MOJOLEARN_RUNPOD_VIA must be auto, rest or graphql, not {mode!r}")
    if url is not None:
        host = (urlparse(url).hostname or "").lower()
        if not (host == "runpod.io" or host.endswith(".runpod.io")):
            return False
    if mode == "graphql":
        return True
    code, curl_exit, method = str(code or "000"), int(curl_exit or 0), method.upper()
    if method == "POST":
        return curl_exit in NOT_SENT_CURL or code in NOT_SENT_HTTP
    if method in ("GET", "DELETE"):
        return code == "000" or code.startswith("5") or curl_exit != 0
    return False


# --------------------------------------------------------------------------------------------------------------
# the REST call -> GraphQL operation
# --------------------------------------------------------------------------------------------------------------
def route(method, url):
    """('list',None) | ('get',id) | ('create',None) | ('delete',id) for a REST pods URL; Refused otherwise."""
    path = urlparse(url).path.rstrip("/")
    m = re.fullmatch(r"(?:/v[12])?/pods(?:/([^/]+))?", path)
    if not m:
        raise Refused(f"no GraphQL equivalent for {method} {path or url}")
    pod = m.group(1)
    if pod is not None and not POD_ID.fullmatch(pod):
        raise Refused(f"invalid pod id {pod!r}")
    op = {("GET", False): "list", ("GET", True): "get", ("POST", False): "create",
          ("DELETE", True): "delete"}.get((method.upper(), pod is not None))
    if op is None:
        raise Refused(f"no GraphQL equivalent for {method} {path}")
    return op, pod


def gql_string(value):
    return json.dumps(str(value))


def gql_value(value):
    """A GraphQL literal: strings quoted, enums passed as Enum(...), lists and input objects recursively."""
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return json.dumps(value)
    if isinstance(value, str):
        return gql_string(value)
    if isinstance(value, list):
        return "[" + ", ".join(gql_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {gql_value(v)}" for k, v in value.items()) + "}"
    raise Refused(f"cannot encode {type(value).__name__}")


class Enum:
    def __init__(self, name):
        if not re.fullmatch(r"[A-Z_]+", name):
            raise Refused(f"invalid enum value {name!r}")
        self.name = name

    def __eq__(self, other):
        return isinstance(other, Enum) and other.name == self.name

    def __repr__(self):
        return f"Enum({self.name})"


def _cloud(value):
    if value not in ("SECURE", "COMMUNITY"):
        raise Refused(f"cloud type must be SECURE or COMMUNITY, not {value!r}")
    return Enum(value)


def _ports(value):
    if not isinstance(value, list) or not all(isinstance(p, str) and re.fullmatch(r"\d+/(tcp|http)", p) for p in value):
        raise Refused(f"ports must be a list like ['22/tcp'], not {value!r}")
    return ",".join(value)


def _env(value):
    if isinstance(value, dict):
        items = list(value.items())
    elif isinstance(value, list) and all(isinstance(e, dict) and set(e) == {"key", "value"} for e in value):
        items = [(e["key"], e["value"]) for e in value]
    else:
        raise Refused("env must be an object {KEY: value} or a list of {key, value}")
    if not all(isinstance(k, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) and isinstance(v, str) for k, v in items):
        raise Refused("env keys must be shell names and values strings")
    return [{"key": k, "value": v} for k, v in items]


def _image(value):
    if not isinstance(value, str) or not value:
        raise Refused("the image is required")
    if APPLE.search(value):
        raise Refused("RunPod pods are Linux; no Apple image, ever (AGENTS.md hard rule)")
    return value


def _positive(name, value, zero_ok=False):
    if type(value) is not int or value < (0 if zero_ok else 1):
        raise Refused(f"{name} must be a {'non-negative' if zero_ok else 'positive'} whole number, not {value!r}")
    return value


def _take(body, allowed):
    unknown = sorted(set(body) - set(allowed))
    if unknown:
        raise Refused("no GraphQL equivalent for field(s) " + ", ".join(unknown) + "; nothing was created")


def _no_entrypoint(body):
    for k in ("dockerEntrypoint", "dockerStartCmd"):
        if body.get(k):
            raise Refused(f"no GraphQL equivalent for {k} (GraphQL has only dockerArgs, which cannot set the "
                          "entrypoint); nothing was created")


def map_create(body):
    """('podFindAndDeployOnDemand'|'deployCpuPod', [input, ...]) for a REST create body (v1 or v2 shape).

    Several inputs only when the REST body listed alternatives (v1 gpuTypeIds / cpuFlavorIds): they are tried in
    the listed order, the next only after a proven no-stock refusal of the one before (what v1 did server side).
    """
    if not isinstance(body, dict):
        raise Refused("the create body is not a JSON object")
    if "gpu" in body or "cpu" in body:                                    # v2 CreatePodRequest
        _take(body, {"name", "image", "cloud", "disk", "startSsh", "ports", "gpu", "cpu", "env"})
        if ("gpu" in body) == ("cpu" in body):
            raise Refused("a v2 create carries exactly one of gpu or cpu")
        if body.get("startSsh") is not True:
            raise Refused("startSsh must be true (the callers reach the pod by direct ssh)")
        common = {"cloudType": _cloud(body.get("cloud", "SECURE")), "name": str(body["name"]),
                  "imageName": _image(body.get("image")), "containerDiskInGb": _positive("disk", body.get("disk")),
                  "ports": _ports(body.get("ports", ["22/tcp"])), "startSsh": True, "supportPublicIp": True}
        if "env" in body:
            common["env"] = _env(body["env"])
        if "gpu" in body:
            gpu = body["gpu"]
            if not isinstance(gpu, dict):
                raise Refused("gpu must be an object")
            _take(gpu, {"id", "count", "minCudaVersion", "allowedCudaVersions", "minVcpuCountPerGpu"})
            count = _positive("gpu.count", gpu.get("count", 1))
            inp = dict(common, gpuTypeId=_gpu_id(gpu.get("id")), gpuCount=count, volumeInGb=0)
            _cuda(inp, gpu.get("minCudaVersion"), gpu.get("allowedCudaVersions"))
            if "minVcpuCountPerGpu" in gpu:  # GraphQL's minVcpuCount is for the whole pod
                inp["minVcpuCount"] = _positive("gpu.minVcpuCountPerGpu", gpu["minVcpuCountPerGpu"]) * count
            return "podFindAndDeployOnDemand", [inp]
        cpu = body["cpu"]
        if not isinstance(cpu, dict):
            raise Refused("cpu must be an object")
        _take(cpu, {"id", "vcpuCount"})
        return "deployCpuPod", [dict(common, instanceId=_instance(cpu.get("id"), cpu.get("vcpuCount")))]
    # v1 flat body
    _no_entrypoint(body)
    if body.get("interruptible"):
        raise Refused("no GraphQL equivalent for interruptible=true (podFindAndDeployOnDemand is on-demand only)")
    if body.get("volumeInGb", 0) not in (0, None):
        raise Refused("v1 volumeInGb other than 0 is not mapped; nothing was created")
    if body.get("supportPublicIp", True) is not True:
        raise Refused("supportPublicIp=false is not mapped (the callers need direct ssh)")
    common = {"cloudType": _cloud(body.get("cloudType", "SECURE")), "name": str(body.get("name", "")),
              "imageName": _image(body.get("imageName")),
              "containerDiskInGb": _positive("containerDiskInGb", body.get("containerDiskInGb")),
              "ports": _ports(body.get("ports", ["22/tcp"])), "startSsh": True, "supportPublicIp": True}
    if not common["name"]:
        raise Refused("the pod name is required")
    if "env" in body:
        common["env"] = _env(body["env"])
    shared = {"name", "imageName", "cloudType", "containerDiskInGb", "volumeInGb", "ports", "supportPublicIp",
              "interruptible", "env", "dockerEntrypoint", "dockerStartCmd"}
    if body.get("computeType") == "CPU" or "cpuFlavorIds" in body:
        _take(body, shared | {"computeType", "cpuFlavorIds", "vcpuCount"})
        flavors = body.get("cpuFlavorIds")
        if not isinstance(flavors, list) or not flavors:
            raise Refused("cpuFlavorIds must be a nonempty list")
        vcpu = body.get("vcpuCount")
        return "deployCpuPod", [dict(common, instanceId=_instance(f, vcpu)) for f in flavors]
    _take(body, shared | {"gpuTypeIds", "gpuCount", "allowedCudaVersions", "minVCPUPerGPU", "minCudaVersion"})
    ids = body.get("gpuTypeIds")
    if not isinstance(ids, list) or not ids:
        raise Refused("gpuTypeIds must be a nonempty list")
    count = _positive("gpuCount", body.get("gpuCount", 1))
    inputs = []
    for g in ids:
        inp = dict(common, gpuTypeId=_gpu_id(g), gpuCount=count, volumeInGb=0)
        _cuda(inp, body.get("minCudaVersion"), body.get("allowedCudaVersions"))
        if "minVCPUPerGPU" in body:
            inp["minVcpuCount"] = _positive("minVCPUPerGPU", body["minVCPUPerGPU"]) * count
        inputs.append(inp)
    return "podFindAndDeployOnDemand", inputs


def _gpu_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"(NVIDIA|AMD) [A-Za-z0-9 .()-]+", value) or APPLE.search(value):
        raise Refused(f"GPU id must be a RunPod NVIDIA or AMD GPU type id, not {value!r}")
    return value


def _cuda(inp, minimum, allowed):
    if minimum is not None and allowed is not None:
        raise Refused("give minCudaVersion or allowedCudaVersions, not both")
    version = re.compile(r"\d+\.\d+")
    if minimum is not None:
        if not isinstance(minimum, str) or not version.fullmatch(minimum):
            raise Refused(f"invalid minCudaVersion {minimum!r}")
        inp["minCudaVersion"] = minimum
    if allowed is not None:
        if not isinstance(allowed, list) or not allowed or not all(isinstance(v, str) and version.fullmatch(v) for v in allowed):
            raise Refused(f"invalid allowedCudaVersions {allowed!r}")
        inp["allowedCudaVersions"] = allowed


def _instance(flavor, vcpu):
    """deployCpuPod's instanceId, `<flavor>-<vcpu>-<memoryGB>` (memory = vCPU x the flavor's GB a vCPU)."""
    if not isinstance(flavor, str) or not CPU_FLAVOR.fullmatch(flavor):
        raise Refused(f"CPU flavor must be cpu3c/cpu3g/cpu3m/cpu5c/cpu5g/cpu5m (RunPod Linux CPU only), not {flavor!r}")
    vcpu = _positive("vcpuCount", vcpu)
    return f"{flavor}-{vcpu}-{vcpu * CPU_CLASS_RAM[flavor[-1]]}"


def document(op, pod=None, mutation=None, inp=None):
    if op == "list":
        return "query { myself { pods { %s } } }" % POD_FIELDS
    if op == "get":
        return "query { pod(input: {podId: %s}) { %s } }" % (gql_string(pod), POD_FIELDS)
    if op == "delete":
        return "mutation { podTerminate(input: {podId: %s}) }" % gql_string(pod)
    if op == "create":
        return "mutation { %s(input: %s) { %s } }" % (mutation, gql_value(inp), CREATE_FIELDS)
    raise Refused(op)


# --------------------------------------------------------------------------------------------------------------
# GraphQL pod -> REST-shaped pod (a superset of the v1 and v2 fields the callers read)
# --------------------------------------------------------------------------------------------------------------
def rest_pod(p):
    out = {k: p.get(k) for k in ("id", "name", "desiredStatus", "costPerHr", "imageName", "gpuCount", "vcpuCount",
                                 "memoryInGb", "containerDiskInGb", "volumeInGb", "machineId", "lastStatusChange")
           if p.get(k) is not None}
    if p.get("desiredStatus"):
        out["status"] = p["desiredStatus"]          # v2's field; GraphQL's desiredStatus is the same enum
    if p.get("costPerHr") is not None:
        out["cost"] = p["costPerHr"]
    if p.get("imageName"):
        out["image"] = p["imageName"]
    if isinstance(p.get("machine"), dict):
        out["machine"] = dict(p["machine"])
    ports = ((p.get("runtime") or {}).get("ports")) or []
    mappings = {}
    for port in ports:
        if (isinstance(port, dict) and port.get("isIpPublic") is True and port.get("type") == "tcp"
                and type(port.get("privatePort")) is int and type(port.get("publicPort")) is int):
            mappings[str(port["privatePort"])] = port["publicPort"]
            if port["privatePort"] == 22 and isinstance(port.get("ip"), str):
                out["publicIp"] = port["ip"]
                out["ssh"] = {"direct": {"host": port["ip"], "port": port["publicPort"], "username": "root"}}
    out["portMappings"] = mappings
    out["via"] = "graphql"
    return out


# --------------------------------------------------------------------------------------------------------------
# the provider call
# --------------------------------------------------------------------------------------------------------------
def post(doc, curlrc=None, timeout=60):
    """(http code string, parsed JSON or None). The key never reaches an argv or the output."""
    payload = json.dumps({"query": doc})
    args = ["curl", "-s", "--max-time", str(timeout), "-o", "-", "-w", "\n%{http_code}",
            "-H", "Content-Type: application/json", "-X", "POST"]
    stdin = payload
    if curlrc:
        args += ["-K", curlrc, "--data-binary", payload]
    else:
        key = os.environ.get("RUNPOD_API_KEY", "")
        if not key and os.path.isfile(KEY_FILE):
            if os.stat(KEY_FILE).st_mode & 0o077:
                raise Refused(f"key file {KEY_FILE} must be mode 600")
            key = Path(KEY_FILE).read_text().strip()
        if not key:
            raise Refused("no RunPod key (RUNPOD_API_KEY, ~/.mojolearn_runpod_key or --curlrc)")
        args += ["-K", "-", "--data-binary", payload]
        stdin = 'header = "Authorization: Bearer %s"\n' % key.strip()
    args.append(GRAPHQL)
    try:
        r = subprocess.run(args, input=stdin, capture_output=True, text=True, timeout=timeout + 15)
    except (OSError, subprocess.TimeoutExpired):
        return "000", None
    text, _, code = r.stdout.rpartition("\n")
    code = code.strip() if re.fullmatch(r"\d{3}", code.strip()) else "000"
    if r.returncode != 0:
        code = "000" if code in ("", "000") else code
    try:
        return code, json.loads(text)
    except ValueError:
        return code, None


def _errors(d):
    return [str(e.get("message", e)) if isinstance(e, dict) else str(e) for e in (d or {}).get("errors") or []]


def _not_executed(d):
    codes = {((e.get("extensions") or {}).get("code")) for e in (d or {}).get("errors") or [] if isinstance(e, dict)}
    return bool(codes) and codes <= {"GRAPHQL_VALIDATION_FAILED", "BAD_USER_INPUT", "GRAPHQL_PARSE_FAILED"}


def rest(method, url, body=None, curlrc=None):
    """(HTTP-like code, REST-shaped body) for one REST call answered through GraphQL."""
    method = method.upper()
    op, pod = route(method, url)
    if op == "create":
        mutation, inputs = map_create(body)
        last = ("000", {"error": "no create attempted"})
        for n, inp in enumerate(inputs, 1):
            code, d = post(document("create", mutation=mutation, inp=inp), curlrc)
            if code != "200" or not isinstance(d, dict):
                if code.startswith("4") and _not_executed(d):
                    return "400", {"error": "; ".join(_errors(d)) or "refused", "via": "graphql"}
                # unreachable or unparsed: the create may have happened; the caller resolves by name
                return (code if code != "200" else "502"), {"error": f"GraphQL create HTTP {code}, unresolved",
                                                             "via": "graphql"}
            result = (d.get("data") or {}).get(mutation)
            if isinstance(result, dict) and isinstance(result.get("id"), str) and POD_ID.fullmatch(result["id"]):
                pod_out = rest_pod(result)
                if mutation == "deployCpuPod":
                    flavor, vcpu, mem = inp["instanceId"].split("-")
                    pod_out["cpu"] = {"id": flavor, "vcpuCount": int(vcpu), "memory": int(mem)}
                else:
                    pod_out.setdefault("machine", {})["gpuTypeId"] = inp["gpuTypeId"]
                return "201", pod_out
            errs = _errors(d)
            message = "; ".join(errs) or "the create returned no pod"
            if result is None and errs and (STOCK.search(message) or _not_executed(d)):
                last = ("400", {"error": message, "via": "graphql", "attempt": n})
                if STOCK.search(message) and n < len(inputs):
                    continue                        # proven no stock: nothing created; the next alternative
                return last
            return "502", {"error": "GraphQL create unresolved: " + message, "via": "graphql"}
        return last
    doc = document(op, pod)
    code, d = post(doc, curlrc)
    if code != "200" or not isinstance(d, dict):
        if code in ("401", "403"):
            return code, {"error": "GraphQL HTTP " + code, "via": "graphql"}
        return (code if code.startswith("5") else "000"), {"error": f"GraphQL HTTP {code}", "via": "graphql"}
    errs = _errors(d)
    data = d.get("data") or {}
    if op == "list":
        pods = (data.get("myself") or {}).get("pods")
        if errs or not isinstance(pods, list) or not all(isinstance(p, dict) and isinstance(p.get("id"), str) for p in pods):
            return "502", {"error": "; ".join(errs) or "invalid pod listing", "via": "graphql"}
        # myself.pods is the whole list (no paging), so the v2 completeness marker is true
        return "200", {"pods": [rest_pod(p) for p in pods],
                       "pagination": {"hasNextPage": False, "nextCursor": None}, "via": "graphql"}
    if op == "get":
        if errs:
            return "502", {"error": "; ".join(errs), "via": "graphql"}
        if data.get("pod") is None and "pod" in data:
            return "404", {"error": "pod not found", "via": "graphql"}
        if not isinstance(data.get("pod"), dict):
            return "502", {"error": "invalid pod answer", "via": "graphql"}
        return "200", rest_pod(data["pod"])
    # delete
    if errs:
        message = "; ".join(errs)
        if re.search(r"not found|does not exist|no pod", message, re.I):
            return "404", {"error": message, "via": "graphql"}
        return "502", {"error": message, "via": "graphql"}
    if "podTerminate" not in data:
        return "502", {"error": "invalid terminate answer", "via": "graphql"}
    return "200", {"via": "graphql"}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    curlrc = None
    if len(args) >= 2 and args[0] == "--curlrc":
        curlrc = args[1]
        args = args[2:]
    try:
        if args and args[0] == "decide" and len(args) in (3, 4, 5):
            # decide METHOD CODE [CURL_EXIT [URL]]: exit 0 = fall back to GraphQL, 1 = keep the REST answer
            return 0 if decide(args[1], args[2], args[3] if len(args) >= 4 else 0,
                               args[4] if len(args) == 5 else None) else 1
        if args and args[0] == "rest" and len(args) in (4, 5):
            # rest METHOD URL OUT [BODY_JSON_FILE]: prints the HTTP-like code, writes the REST-shaped body to OUT
            body = json.loads(Path(args[4]).read_text()) if len(args) == 5 else None
            code, out = rest(args[1], args[2], body, curlrc)
            Path(args[3]).write_text(json.dumps(out) + "\n")
            print(code, end="")
            return 0
        if args and args[0] == "map" and len(args) == 2:
            # map BODY_JSON_FILE: prints the mutation documents a create would send (no call; for dry runs)
            mutation, inputs = map_create(json.loads(Path(args[1]).read_text()))
            for inp in inputs:
                print(document("create", mutation=mutation, inp=inp))
            return 0
    except Refused as error:
        if args and args[0] == "rest" and len(args) >= 4:
            Path(args[3]).write_text(json.dumps({"error": "refused before any GraphQL call: " + str(error),
                                                 "via": "graphql"}) + "\n")
            print("400", end="")
            return 0
        print("RunPod GraphQL fallback refused: " + str(error), file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print("RunPod GraphQL fallback failed: " + str(error), file=sys.stderr)
        return 2
    print("usage: runpod_graphql.py [--curlrc FILE] decide METHOD CODE [CURL_EXIT [URL]] | rest METHOD URL OUT [BODY] | map BODY",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
