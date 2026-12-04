#!/usr/bin/env python3
"""Check tools/runpod_graphql.py's documents against RunPod's LIVE GraphQL schema without creating or deleting anything.

RunPod disables introspection, so the check is validation-only: every mutation document is sent with an extra
top-level field `zzNeverAField`, which no schema has. GraphQL validates the whole document before executing any of
it, so the server answers with validation errors and runs nothing; the only error expected is the one about
zzNeverAField. Any other error names a field, type or enum the mapping gets wrong. The two queries (pod listing,
one unknown pod id) are read-only and run for real.

    python3 tools/ops/runpod_graphql_schema_probe.py            # key from RUNPOD_API_KEY or ~/.mojolearn_runpod_key

Exit 0 when every document validates. Prints no key. Serial by nature: a handful of small requests.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runpod_graphql as g  # noqa: E402

GUARD = "zzNeverAField"
BODIES = {
    "v2 NVIDIA (dev_pod.sh, nvidia_central.sh)": {
        "name": "mojolearn-probe", "image": "img", "cloud": "SECURE", "disk": 80, "startSsh": True,
        "ports": ["22/tcp"], "gpu": {"id": "NVIDIA L40S", "count": 2, "minCudaVersion": "13.0", "minVcpuCountPerGpu": 8}},
    "v2 CPU (dev_pod.sh --vendor cpu, cpu_central.sh)": {
        "name": "mojolearn-probe", "image": "runpod/base:1.3.1-ubuntu2204", "cloud": "SECURE", "disk": 100,
        "startSsh": True, "ports": ["22/tcp"], "cpu": {"id": "cpu5c", "vcpuCount": 32}},
    "v1 CPU (runpod_cpu_leg.sh)": {
        "name": "mojolearn-cpu-probe", "imageName": "runpod/base:1.3.1-ubuntu2204", "computeType": "CPU",
        "cpuFlavorIds": ["cpu3c"], "vcpuCount": 8, "containerDiskInGb": 40, "volumeInGb": 0, "ports": ["22/tcp"],
        "supportPublicIp": True, "cloudType": "SECURE", "env": {"A": "b"}},
    "v1 GPU (release_wheel_smoke.sh, gemm_remote_leg.sh)": {
        "name": "mojolearn-smoke-probe", "imageName": "img", "gpuTypeIds": ["NVIDIA L4"], "gpuCount": 1,
        "cloudType": "SECURE", "containerDiskInGb": 30, "volumeInGb": 0, "ports": ["22/tcp"],
        "supportPublicIp": True, "interruptible": False, "allowedCudaVersions": ["13.0"]},
}


def main():
    bad = 0
    for label, body in BODIES.items():
        mutation, inputs = g.map_create(body)
        doc = g.document("create", mutation=mutation, inp=inputs[0])
        assert doc.startswith("mutation { ")
        doc = doc.replace("mutation { ", "mutation { %s " % GUARD, 1)
        code, d = g.post(doc)
        errors = g._errors(d)
        other = [e for e in errors if GUARD not in e]
        ok = bool(errors) and not other and not (d or {}).get("data")
        bad += not ok
        print(("OK  " if ok else "BAD ") + label + ("" if ok else f": HTTP {code} {other or errors}"))
    terminate = g.document("delete", "zzzznotapod00").replace("mutation { ", "mutation { %s " % GUARD, 1)
    code, d = g.post(terminate)
    other = [e for e in g._errors(d) if GUARD not in e]
    bad += bool(other) or not g._errors(d)
    print(("OK  " if not other and g._errors(d) else "BAD ") + "podTerminate (validation only)")
    for label, (method, url) in {"list": ("GET", "https://rest.runpod.io/v1/pods"),
                                 "get unknown id": ("GET", "https://rest.runpod.io/v1/pods/zzzznotapod00")}.items():
        code, body = g.rest(method, url)
        want = "200" if label == "list" else "404"
        bad += code != want
        print(("OK  " if code == want else "BAD ") + f"{label}: HTTP {code}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
