"""tools/cpu_central.sh, the CPU check box (lane fx-cpu-box-checks, 2026-11-19): argument handling and every refusal
path, with NO rental and no RunPod call (MOJOLEARN_NVC_NO_API=1, the cap and balance from test variables). Also the CPU
request builder and instance pick in tools/runpod_gpu_request.py, the dev_pod.sh CPU refusals, and the box job's
argument and preflight handling."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import runpod_gpu_request as rgr  # noqa: E402

CPC = ROOT / "tools/cpu_central.sh"
DEVPOD = ROOT / "tools/dev_pod.sh"
JOB = ROOT / "tools/ops/cpu_box_checks_job.sh"
STEPS = ROOT / "tools/ops/native_checks_steps.sh"


def env_for(tmp_path, **extra):
    # CPU_CHECK_*: a run inside a box check job inherits that job's CPU_CHECK_SHA / CPU_CHECK_SUITE (cpu_central.sh
    # check --env), and the job script under test took them as its arguments: no usage, then "needs
    # MOJOLEARN_RESULTS_DIR" (box job nvc-cpuchk-20261120T174232Z-018cbd)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MOJOLEARN_", "CPC_", "RUNPOD_", "CPU_CHECK", "NVC_"))}
    env.update(MOJOLEARN_CPC_HOME=str(tmp_path / "cpc"), MOJOLEARN_DEVPOD_STATE=str(tmp_path / "devpods"),
               MOJOLEARN_NVC_NO_API="1", MOJOLEARN_RUNPOD_KEY_FILE=str(tmp_path / "no-key"),
               MOJOLEARN_PERSIST_HOME=str(tmp_path / "persist"), MOJOLEARN_DEVPOD_DISK_GB="100",
               TMPDIR=str(tmp_path), CPC_ALLOW_UNPUSHED="1")
    env.update(extra)
    return env


def run(tmp_path, *args, script=CPC, **extra):
    return subprocess.run(["bash", str(script), *args], env=env_for(tmp_path, **extra), capture_output=True,
                          text=True, timeout=120, cwd=ROOT)


def no_box_rented(tmp_path):
    return not (tmp_path / "devpods" / "cpc1").exists()


def test_usage_and_unknown_command(tmp_path):
    got = run(tmp_path)
    assert got.returncode == 2 and "cpu_central.sh up [minutes]" in got.stdout
    got = run(tmp_path, "nonsense")
    assert got.returncode == 2


@pytest.mark.parametrize("cmd", [["up"], ["down"], ["tools", "HEAD"], ["restore", "--dry-run"]])
def test_provisioning_is_orchestrator_only(tmp_path, cmd):
    got = run(tmp_path, *cmd)
    assert got.returncode != 0 and "only the orchestrator" in got.stderr
    assert no_box_rented(tmp_path)


@pytest.mark.parametrize("cmd", [["check", "HEAD"], ["status"], ["log", "cpc1-0001"], ["summary", "0001"],
                                 ["cancel", "cpc1-0001"], ["sh", "true"]])
def test_no_box_refuses_every_box_command(tmp_path, cmd):
    got = run(tmp_path, *cmd)
    assert got.returncode != 0 and "the CPU check box is not up" in got.stderr, got.stderr


def test_check_filter_takes_globs_and_comma_lists(tmp_path):
    # lane fx-leftovers item 6: `*` travels as `%`, which the submit's --env rule refused, and so did every filter
    # with a star. A star glob, a comma list and both pass the filter check and reach the box lookup (no box here);
    # a value the job line cannot carry is refused by name before any box is touched.
    for good in ("arena_*", "arena_,svm_", "core/*_check.mojo,capi/*.mojo", "x_decomp*,*labels*"):
        got = run(tmp_path, "check", "HEAD", "native", "--filter", good)
        assert got.returncode != 0 and "--filter" not in got.stderr, (good, got.stderr)
        assert "the CPU check box is not up" in got.stderr, (good, got.stderr)
    for bad in ("a b", "it's", 'a"b', "a;b"):
        got = run(tmp_path, "check", "HEAD", "native", "--filter", bad)
        assert got.returncode != 0 and "--filter" in got.stderr, (bad, got.stderr)
    assert no_box_rented(tmp_path)


def test_record_references_is_the_orchestrators_native_filtered_run_only(tmp_path):
    # the release checks' CPU-column recording run (tests/native/release_common.mojo): refused by name before any box
    # is touched unless the orchestrator asks it of the native suite for named checks; then it reaches the box lookup
    want = "--record-references: MOJOLEARN_ORCHESTRATOR=1 check <sha> native --filter"
    for args, extra in ((["native", "--filter", "release_byte_lm_check", "--record-references"], {}),
                        (["native", "--record-references"], {"MOJOLEARN_ORCHESTRATOR": "1"}),
                        (["release", "--filter", "release_*", "--record-references"], {"MOJOLEARN_ORCHESTRATOR": "1"}),
                        (["--filter", "release_*", "--record-references"], {"MOJOLEARN_ORCHESTRATOR": "1"})):
        got = run(tmp_path, "check", "HEAD", *args, **extra)
        assert got.returncode != 0 and want in got.stderr, (args, got.stderr)
    got = run(tmp_path, "check", "HEAD", "native", "--filter", "release_byte_lm_check", "--record-references",
              MOJOLEARN_ORCHESTRATOR="1")
    assert got.returncode != 0 and want not in got.stderr and "the CPU check box is not up" in got.stderr, got.stderr
    assert no_box_rented(tmp_path)


def test_job_filter_reads_percent_as_star_over_comma_globs():
    sys.path.insert(0, str(ROOT / "tools/ops"))
    import native_checks_report as ncr
    names = ["arena_rows", "arena_cols", "svm_fit", "labels_scope_cpu"]
    assert ncr.select(names, "arena_%") == ["arena_cols", "arena_rows"]
    assert ncr.select(names, "arena_rows,svm_%") == ["arena_rows", "svm_fit"]
    assert ncr.select(names, "%labels%, svm_fit") == ["labels_scope_cpu", "svm_fit"]


def test_check_argument_handling(tmp_path):
    got = run(tmp_path, "check")
    assert got.returncode != 0 and "check <sha>" in got.stderr
    got = run(tmp_path, "check", "HEAD", "native", "--bogus")
    assert got.returncode != 0 and "unexpected '--bogus'" in got.stderr
    got = run(tmp_path, "check", "HEAD", "--cap", "x")
    assert got.returncode != 0 and "--cap MIN" in got.stderr
    got = run(tmp_path, "check", "HEAD", "--timeout", "0")
    assert got.returncode != 0 and "--timeout S" in got.stderr
    got = run(tmp_path, "check", "no-such-commit-anywhere")
    assert got.returncode != 0 and "no commit" in got.stderr
    for bad in ("log", "cancel"):
        got = run(tmp_path, bad, "nvc1-x")
        assert got.returncode != 0 and "a job id is cpc1-<n>" in got.stderr


def test_up_refuses_at_the_account_cap(tmp_path):
    got = run(tmp_path, "up", MOJOLEARN_ORCHESTRATOR="1", MOJOLEARN_RENT_GUARD_TEST_PODS="12 3",
              MOJOLEARN_NVC_TEST_BALANCE="100")
    assert got.returncode != 0 and "rent_guard.sh refused" in got.stderr and "REFUSED" in got.stderr
    assert no_box_rented(tmp_path)


def test_up_refuses_a_low_balance(tmp_path):
    got = run(tmp_path, "up", MOJOLEARN_ORCHESTRATOR="1", MOJOLEARN_RENT_GUARD_TEST_PODS="1 0",
              MOJOLEARN_NVC_TEST_BALANCE="3")
    assert got.returncode != 0 and "under $10" in got.stderr
    assert no_box_rented(tmp_path)


def test_up_minutes_bounds(tmp_path):
    for bad in ("0", "241", "x"):
        got = run(tmp_path, "up", bad, MOJOLEARN_ORCHESTRATOR="1")
        assert got.returncode != 0 and "1..240" in got.stderr
    got = run(tmp_path, "up", "60", "70", MOJOLEARN_ORCHESTRATOR="1")
    assert got.returncode != 0 and "unexpected" in got.stderr


@pytest.mark.parametrize("var,value", [("MOJOLEARN_DEVPOD_CPU_IMAGE", "apple/silicon-runner:1"),
                                       ("MOJOLEARN_CPC_FLAVORS", "macos-m2"),
                                       ("CPC_PROVIDER", "darwin-cloud")])
def test_anything_apple_is_refused_before_anything_else(tmp_path, var, value):
    for cmd in (["up"], ["check", "HEAD"], ["status"]):
        got = run(tmp_path, *cmd, MOJOLEARN_ORCHESTRATOR="1", MOJOLEARN_RENT_GUARD_TEST_PODS="0 0", **{var: value})
        assert got.returncode != 0 and "Apple machine" in got.stderr, (cmd, got.stderr)
    assert no_box_rented(tmp_path)


def test_other_provider_is_refused(tmp_path):
    got = run(tmp_path, "status", CPC_PROVIDER="elsewhere")
    assert got.returncode != 0 and "CPC_PROVIDER must be runpod" in got.stderr


def test_up_prints_the_picked_request_without_renting(tmp_path):
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps({"data": {"cpuFlavors": [
        {"id": "cpu3c", "maxVcpu": 32, "ramMultiplier": 2}, {"id": "cpu5c", "maxVcpu": 32, "ramMultiplier": 2},
        {"id": "cpu3g", "maxVcpu": 64, "ramMultiplier": 4}, {"id": "cpu3m", "maxVcpu": 16, "ramMultiplier": 8}]}}))
    got = run(tmp_path, "up", MOJOLEARN_ORCHESTRATOR="1", MOJOLEARN_RENT_GUARD_TEST_PODS="1 0",
              MOJOLEARN_CPC_CATALOG=str(cat), MOJOLEARN_CPC_PRINT_REQUEST="1", CPC_MIN_RAM_PER_VCPU="2")
    assert got.returncode == 0, got.stderr
    assert "64 vCPU of flavors cpu3g" in got.stdout and "RunPod's CPU catalog" in got.stdout
    req = json.loads(got.stdout.split("request: ", 1)[1].strip())
    # the RunPod API v2 CreatePodRequest (runpod/docs api-reference-v2/openapi.json): one flavor, a vCPU count
    assert req["cpu"] == {"id": "cpu3g", "vcpuCount": 64} and req["image"] and req["startSsh"] is True
    assert req["ports"] == ["22/tcp"] and req["cloud"] == "SECURE" and isinstance(req["disk"], int)
    assert not {"gpu", "gpuTypeIds", "imageName", "computeType", "cpuFlavorIds", "vcpuCount", "queue"} & set(req)
    assert no_box_rented(tmp_path)
    # no catalog: the fallback order at the minimum vCPUs
    got = run(tmp_path, "up", MOJOLEARN_ORCHESTRATOR="1", MOJOLEARN_RENT_GUARD_TEST_PODS="1 0",
              MOJOLEARN_CPC_PRINT_REQUEST="1")
    # the default is 8 GB a vCPU (2026-11-20: on 2 GB a vCPU memory-admitted parse groups kept 3.5 of 32 cores busy)
    assert got.returncode == 0 and "fallback order" in got.stdout and "32 vCPU of flavors cpu5m,cpu3m" in got.stdout


def test_cpu_pick_rules():
    cat = [{"id": "cpu3c", "maxVcpu": 32, "ramMultiplier": 2, "pricePerVcpu": 0.03},
           {"id": "cpu5c", "maxVcpu": 32, "ramMultiplier": 2, "pricePerVcpu": 0.025},
           {"id": "cpu3g", "maxVcpu": 32, "ramMultiplier": 4, "pricePerVcpu": 0.04},
           {"id": "cpu5g", "maxVcpu": 8, "ramMultiplier": 4, "pricePerVcpu": 0.01}]
    assert rgr.pick_cpu_instance(cat, 32, 2) == (["cpu5c", "cpu3c", "cpu3g"], 32)     # cheapest per vCPU first
    assert rgr.pick_cpu_instance(cat, 32, 4) == (["cpu3g"], 32)                       # >= 4 GB a vCPU
    assert rgr.pick_cpu_instance(None, 32, 2)[0][:2] == ["cpu5c", "cpu3c"]
    assert all(f[-1] in "gm" for f in rgr.pick_cpu_instance([], 48, 4)[0])
    with pytest.raises(ValueError):
        rgr.pick_cpu_instance(None, 32, 16)
    # v2 takes only a power-of-two vCPU count: a 48-vCPU flavor offers 32; the fallback rounds the minimum up
    assert rgr.pick_cpu_instance([{"id": "cpu5c", "maxVcpu": 48, "ramMultiplier": 2}], 32, 2) == (["cpu5c"], 32)
    assert rgr.pick_cpu_instance(None, 48, 2)[1] == 64
    with pytest.raises(ValueError):
        rgr.pick_cpu_instance([{"id": "cpu5c", "maxVcpu": 48, "ramMultiplier": 2}], 48, 2)


def test_cpu_request_refusals():
    good = rgr.build_cpu_request("n", "runpod/base:1.3.1-ubuntu2204", "cpu5c,cpu3c", 32, 100, env={})
    assert good == {"name": "n", "image": "runpod/base:1.3.1-ubuntu2204", "cloud": "SECURE", "disk": 100,
                    "startSsh": True, "ports": ["22/tcp"], "cpu": {"id": "cpu5c", "vcpuCount": 32}}
    # one flavor per create attempt, in our order, wrapping
    assert [rgr.build_cpu_request("n", "runpod/base:1", "cpu5c,cpu3c", 32, 100, a, env={})["cpu"]["id"]
            for a in range(3)] == ["cpu5c", "cpu3c", "cpu5c"]
    assert rgr.build_cpu_request("n", "runpod/base:1", "cpu5c", 32, 100,
                                 env={"MOJOLEARN_DEVPOD_CLOUD_TYPE": "COMMUNITY"})["cloud"] == "COMMUNITY"
    for vcpu in (24, 48, 1024):
        with pytest.raises(ValueError):
            rgr.build_cpu_request("n", "runpod/base:1", "cpu5c", vcpu, 100, env={})
    with pytest.raises(ValueError):
        rgr.build_cpu_request("n", "runpod/base:1", "cpu5c", 32, 100, -1, env={})
    for flavors in ("m2pro", "applem2", "cpu4c", ""):
        with pytest.raises(ValueError):
            rgr.build_cpu_request("n", "runpod/base:1", flavors, 32, 100, env={})
    with pytest.raises(ValueError, match="Apple"):
        rgr.build_cpu_request("n", "ghcr.io/x/macos-runner:1", "cpu5c", 32, 100, env={})
    with pytest.raises(ValueError):
        rgr.build_cpu_request("n", "runpod/base:1", "cpu5c", 1, 100, env={})


def test_cpu_request_cli_attempt(tmp_path):
    out = tmp_path / "req.json"
    for args, want in (([], "cpu5c"), (["1"], "cpu3c")):
        got = subprocess.run([sys.executable, str(ROOT / "tools/runpod_gpu_request.py"), "cpu", str(out), "n",
                              "runpod/base:1", "cpu5c,cpu3c", "32", "100", *args], capture_output=True, text=True)
        assert got.returncode == 0, got.stderr
        assert json.loads(out.read_text())["cpu"]["id"] == want
    got = subprocess.run([sys.executable, str(ROOT / "tools/runpod_gpu_request.py"), "cpu", str(out), "n",
                          "runpod/base:1", "cpu5c", "48", "100"], capture_output=True, text=True)
    assert got.returncode != 0 and "power of two" in got.stderr


def test_dev_pod_cpu_create_is_v2():
    """The CPU create, readiness and delete use v2: the v1 host rest.runpod.io stopped resolving (2026-11-20)."""
    src = DEVPOD.read_text()
    assert 'if [ "$4" = 1 ]; then rp_select_api 1; else rp_select_api 2; fi' in src
    assert '"$CPU_VCPU" "$DISK_GB" "$((attempt - 1))"' in src
    assert "create HTTP 202 (queued)" in src


def test_dev_pod_cpu_refusals(tmp_path):
    got = run(tmp_path, "up", "cpc1", "60", "--vendor", "cpu", script=DEVPOD)
    assert got.returncode != 0 and "only tools/cpu_central.sh rents the CPU check box" in got.stderr
    assert no_box_rented(tmp_path)
    for cmd, word in ((["extend", "cpc1"], "nothing extended"), (["down", "cpc1"], "tools/cpu_central.sh down"),
                      (["run", "cpc1", "true"], "tools/cpu_central.sh check/sh"),
                      (["sync", "cpc1", str(ROOT)], "tools/cpu_central.sh check/sh")):
        got = run(tmp_path, *cmd, script=DEVPOD)
        assert got.returncode != 0 and word in got.stderr, (cmd, got.stderr)
    got = run(tmp_path, "up", "x", "60", "--vendor", "sparc", script=DEVPOD)
    assert got.returncode != 0 and "nvidia, amd or cpu" in got.stderr
    got = run(tmp_path, "seed", "cpc1", "HEAD", "/root/x", script=DEVPOD)
    assert got.returncode != 0 and "no box for cpc1" in got.stderr


def test_box_job_arguments_and_preflight(tmp_path):
    for args in ([], ["abc"], ["0" * 40, "everything"]):
        got = run(tmp_path, *args, script=JOB)
        assert got.returncode == 2 and "usage" in got.stderr
    got = run(tmp_path, "--preflight", "0" * 40, "native", script=JOB, CPU_CHECKS_HOME=str(tmp_path / "box"))
    assert got.returncode != 0 and "PREFLIGHT FAIL" in got.stdout and "is not in" in got.stdout
    assert "PREFLIGHT ok steps script" in got.stdout
    # the sha and suite also come from the submit's --env values
    got = run(tmp_path, "--preflight", script=JOB, CPU_CHECKS_HOME=str(tmp_path / "box"), CPU_CHECK_SHA="1" * 40,
              CPU_CHECK_SUITE="tools")
    assert "PREFLIGHT FAIL" in got.stdout and "usage" not in got.stderr


def test_steps_script_names_its_steps(tmp_path):
    got = run(tmp_path, script=STEPS)
    assert got.returncode == 2 and "plan" in got.stdout and "shard" in got.stdout
    text = STEPS.read_text()
    for step in ("plan", "build", "shard", "summary"):
        assert f"step_{step}() {{" in text
    # (lane old-python-core r3, 2026-12-08: parse_group and verdict parsed the old package's merged binding groups;
    # they are gone with them)
    assert "step_parse_group() {" not in text and "step_verdict() {" not in text
    job = JOB.read_text()
    # the box job calls the steps script and the ref's tool test runner, never its own copy of them
    for step in ("plan", "build", "shard", "summary"):
        assert f'bash "$STEPS" {step}' in job, step
    assert "bash tools/run_tool_tests.sh" in job and "mojo build" not in job
    assert "busy_sampler" in job and "BUSY" in job and "busy cores of" in job


CATALOG_20261120 = {"data": {"cpuFlavors": [
    {"id": f"cpu{g}{c}", "groupId": f"cpu{g}", "minVcpu": 2, "maxVcpu": 32, "ramMultiplier": {"c": 2, "g": 4, "m": 8}[c]}
    for g in (3, 5) for c in "cgm"]}}


def test_vcpu_above_the_flavor_limit_is_refused_before_any_provider_call(tmp_path):
    """cpu5m takes 2..32 vCPU (RunPod's catalog, 2026-11-20): a pinned 64 is refused before the create (fx-cpu-box-wait)."""
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps(CATALOG_20261120))
    rows = CATALOG_20261120["data"]["cpuFlavors"]
    with pytest.raises(ValueError, match="takes 2..32"):
        rgr.check_cpu_vcpu(rows, "cpu5m", 64)
    with pytest.raises(ValueError, match="not in RunPod's CPU catalog"):
        rgr.check_cpu_vcpu(rows, "cpu7m", 32)
    rgr.check_cpu_vcpu(rows, "cpu5m,cpu3m", 32)
    rgr.check_cpu_vcpu(None, "cpu5m", 64)          # no catalog: nothing known, the API refuses with nothing created
    got = run(tmp_path, "up", MOJOLEARN_ORCHESTRATOR="1", MOJOLEARN_RENT_GUARD_TEST_PODS="1 0",
              MOJOLEARN_CPC_CATALOG=str(cat), MOJOLEARN_CPC_PRINT_REQUEST="1", MOJOLEARN_CPC_FLAVORS="cpu5m",
              MOJOLEARN_CPC_VCPU="64")
    assert got.returncode != 0 and "takes 2..32" in got.stderr and "request:" not in got.stdout
    assert no_box_rented(tmp_path)
    # the default pick on that catalog: the memory-optimized flavors at 32
    got = run(tmp_path, "up", MOJOLEARN_ORCHESTRATOR="1", MOJOLEARN_RENT_GUARD_TEST_PODS="1 0",
              MOJOLEARN_CPC_CATALOG=str(cat), MOJOLEARN_CPC_PRINT_REQUEST="1")
    assert got.returncode == 0, got.stderr
    assert "32 vCPU of flavors cpu5m,cpu3m" in got.stdout and "8 GB a vCPU" in got.stdout


def test_two_boxes(tmp_path):
    # (lane w645: up to three boxes, one per target)
    got = run(tmp_path, "status", CPC_BOX="cpc4")
    assert got.returncode != 0 and "cpc1..cpc3" in got.stderr
    for cmd in (["status", "cpc2-0001"], ["summary", "cpc2-0004"], ["log", "cpc2-0001"]):
        got = run(tmp_path, *cmd)
        assert got.returncode != 0 and "the CPU check box is not up (cpc2)" in got.stderr, (cmd, got.stderr)
    got = run(tmp_path, "status", "cpc2-0001", CPC_BOX="cpc1")
    assert got.returncode != 0 and "is on cpc2" in got.stderr
    got = run(tmp_path, "up", "--x", CPC_BOX="cpc2", MOJOLEARN_ORCHESTRATOR="1")
    assert got.returncode != 0 and not (tmp_path / "devpods" / "cpc2").exists()
    src = CPC.read_text()
    assert "CPC_LANE=cpuchk${1#cpc}" in src and "choose_box" in src


def test_a_box_is_named_by_box_before_or_after_the_command(tmp_path):
    # lane w645: ONE BOX PER TARGET: `--box cpcN` names the box of up / check / wait / down and the rest
    for args in (["--box", "cpc3", "status"], ["status", "--box", "cpc3"], ["--box", "cpc3", "summary", "0002"]):
        got = run(tmp_path, *args)
        assert got.returncode != 0 and "the CPU check box is not up (cpc3)" in got.stderr, (args, got.stderr)
    got = run(tmp_path, "--box", "cpc4", "status")
    assert got.returncode != 0 and "cpc1..cpc3" in got.stderr
    got = run(tmp_path, "up", "--box", "cpc3", "--x", MOJOLEARN_ORCHESTRATOR="1")
    assert got.returncode != 0 and not (tmp_path / "devpods" / "cpc3").exists()
    got = run(tmp_path, "--box", "cpc2", "wait", "cpc3-0001")
    assert got.returncode != 0 and "is on cpc3" in got.stderr
    got = run(tmp_path, "down", "--box", "cpc2")
    assert got.returncode != 0 and "only the orchestrator" in got.stderr
    # nothing rents by itself: every `up` stays the orchestrator's, the Apple refusal runs first for every box
    got = run(tmp_path, "--box", "cpc2", "up", MOJOLEARN_CPC_FLAVORS="apple-m2")
    assert got.returncode != 0 and "Apple" in got.stderr and not (tmp_path / "devpods" / "cpc2").exists()


def test_check_targets_one_box_per_target(tmp_path):
    for args, words in ((["main", "--targets", "sm_80"], "only the compile tier builds GPU-target libraries alone"),
                        (["compile", "--targets", "sm_89"], "--targets host,sm_80,gfx942"),
                        (["native", "--targets", "host"], "--targets is for a tier")):
        got = run(tmp_path, "check", "HEAD", *args)
        assert got.returncode != 0 and words in got.stderr, (args, got.stderr)
    got = run(tmp_path, "check", "HEAD", "compile", "--targets", "sm_80,gfx942")
    assert got.returncode != 0 and "the CPU check box is not up" in got.stderr and no_box_rented(tmp_path)
    got = run(tmp_path, "0" * 40, "native", "main", script=JOB, CPU_CHECK_TARGETS="sm_80")
    assert got.returncode == 2 and "has no host" in got.stderr
    got = run(tmp_path, "0" * 40, "native", "compile", script=JOB, CPU_CHECK_TARGETS="sm_89")
    assert got.returncode == 2 and "usage" in got.stderr
    job = JOB.read_text()
    tier = job[job.index('if [ "$TIER" = compile ]; then\n'):job.index('elif [ "$TIER" != suite ]; then\n    if {')]
    assert "if want_target host; then" in tier
    assert 'want_target "$t" && FAST_LIBS+=("$t")' in job and 'want_target "$t" && FAST_PROGS+=("$t")' in job


def test_down_of_one_box_never_touches_another(tmp_path):
    # audit w645a: two boxes, each its own state; `down` of the one that is not up refuses and leaves the other's
    # state, dead-man and lane file as they were, and rents nothing
    st = tmp_path / "devpods" / "cpc1"
    st.mkdir(parents=True)
    (st / "state.env").write_text("SSH_TARGET=root@192.0.2.1\nPOD_ID=pod-cpc1\nGPU='cpu3c 32 vCPU'\nCOST_HR=1.0\n")
    before = (st / "state.env").read_text()
    got = run(tmp_path, "--box", "cpc2", "down", MOJOLEARN_ORCHESTRATOR="1")
    assert got.returncode != 0, got.stdout
    assert (st / "state.env").read_text() == before and not (tmp_path / "devpods" / "cpc2").exists()
    src = CPC.read_text()
    down = src[src.index("\ndown)\n"):]
    assert '"$DEVPOD" down "$CPC_KEY"' in down and "for k in" not in down   # one box, by its own key


def test_the_cap_comes_from_the_plan_and_the_watcher_follows_it():
    # lane w645: no fixed 180 minutes for a library rebuild; `wait` never gives up before the job's own cap
    src = CPC.read_text()
    chk = src[src.index("\ncheck)\n"):src.index("\nevidence)\n")]
    assert 'if [ "$cap_given" = 0 ]; then' in chk and 'plan_cap "$sha" "$tier" "$targets" "$fast_pass"' in chk
    assert chk.index("plan_cap ") > chk.index("need_box") and chk.index("plan_cap ") < chk.index("central_submit")
    assert 'tools/ops/compile_sched.py" plan --only' in src and "alloc_cores" in src
    wait = src[src.index("\nwait)\n"):src.index("\ncancel)\n")]
    assert "job_cap_min" in wait and "follow=1; maxm=720" in wait
    # audit w645a: the limit counts from the job's own start (the runner's `started`), from now while it is queued
    assert "new_end=$(( read_at - ran + ( $1 + 30 ) * 60 ))" in wait and '[ "$(date +%s)" -ge "$end_at" ]' in wait
    cap_fn = src[src.index("job_cap_min() {"):src.index("summary_verdict() {")]
    assert "$d/started" in cap_fn and "e=-" in cap_fn and "[ -s \\$d/started ]" in cap_fn
    job = JOB.read_text()
    assert "CPU_CHECKS_LIB_SECONDS:-3600" not in job
    assert "compile_sched.py plan --cores" in job and 'echo "$need" > "$GQ_JOB_DIR/cap_min"' in job
    assert "trap on_job_term TERM" in job and "STOPPED by TERM after" in job
    # the library units wait for the box's compile cores, host first, the GPU targets on what is left
    assert 'lib-cpu|libcore-cpu) cmd=(env "${LIB_SLOTS_ENV[@]}" MOJOLEARN_COMPILE_PRIORITY=0' in job
    assert 'fastlib-*) cmd=(nice -n 10 env "${LIB_SLOTS_ENV[@]}" MOJOLEARN_COMPILE_PRIORITY=2' in job


SCHED = ROOT / "tools/ops/box_mem_sched.sh"
SCHED_DRIVER = r"""
set -u
. "$1"
SCHED_HOME=$2; SCHED_TAG=$3; RES=$4; BUDGET_KB=$5; TOTAL_KB=$6; CORES=4; BUSY_FILE=$SCHED_HOME/busy
SCHED_TICK=0.2; SCHED_REPORT_S=1; SCHED_RESERVE_S=1
say() { echo "[$SCHED_TAG] $*"; }
run_unit() {  # the unit sleeps its seconds (the name's last field) and passes
    local name=$1 secs=${1##*_}
    ( sleep "$secs"; echo 0 > "$RES/rc/$name" ) > /dev/null 2>&1 < /dev/null 7>&- 8>&- 9>&- &
    UNIT_PID=$!
}
QUEUE=()
shift 6
for u in "$@"; do QUEUE+=("$u"); done
sched_loop
echo "LOOP-END $SCHED_TAG"
"""


@pytest.mark.skipif(not __import__("shutil").which("flock"), reason="flock (util-linux) is on the box and the Linux runners")
def test_units_wait_for_memory_across_jobs_and_never_end_unrun(tmp_path):
    """2026-11-20: six checks queued behind cpc1-0001 each ended within a minute with every unit 'no result'; the
    scheduler died on its minute report with nothing running. Now: job B's units wait while job A holds the budget,
    then all run; a unit above the budget runs alone; only one above the whole allocation is 'cannot fit'."""
    home = tmp_path / "box"; home.mkdir()
    (home / "busy").write_text("1.0\n")       # below 80 percent of 4 cores: the reason line is printed
    driver = tmp_path / "driver.sh"; driver.write_text(SCHED_DRIVER)
    gib = 1048576
    budget, total = 10 * gib, 12 * gib

    def job(tag, *units):
        res = tmp_path / tag; (res / "rc").mkdir(parents=True)
        return res, subprocess.Popen(["bash", str(driver), str(SCHED), str(home), tag, str(res), str(budget), str(total),
                                      *units], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    res_a, a = job("A", f"a1_3\tx\t{8 * gib}", f"a2_3\tx\t{2 * gib}")
    import time
    time.sleep(1)
    res_b, b = job("B", f"b1_1\tx\t{4 * gib}", f"b2_1\tx\t{11 * gib}", f"b3_1\tx\t{1 * gib}", f"b4_1\tx\t{13 * gib}")
    out_a, _ = a.communicate(timeout=60)
    out_b, _ = b.communicate(timeout=60)
    assert "LOOP-END A" in out_a and "unbound" not in out_a, out_a
    assert "LOOP-END B" in out_b and "unbound" not in out_b, out_b
    for name in ("a1_3", "a2_3"):
        assert (res_a / "rc" / name).read_text().strip() == "0"
    for name in ("b1_1", "b2_1", "b3_1"):
        assert (res_b / "rc" / name).read_text().strip() == "0", out_b
    assert not (res_b / "rc" / "b4_1").exists()
    assert "cannot fit: needs 13.0 GiB of 12.0" in (res_b / "notrun" / "b4_1").read_text()
    # B waited on memory while A held it, said so, and reported busy cores of total
    assert "BUSY 1.0 of 4 cores" in out_b and "BELOW 80%" in out_b
    assert "waiting on memory" in out_b or "reserve " in out_b, out_b
    assert not list((home / "ledger").iterdir()) and not list((home / "reserve").iterdir())


def _sched_job(tmp_path, home, tag, budget, total, *units, env=None):
    driver = tmp_path / "driver.sh"
    driver.write_text(SCHED_DRIVER)
    res = tmp_path / tag
    (res / "rc").mkdir(parents=True)
    run_env = dict(os.environ, **(env or {}))
    return res, subprocess.Popen(["bash", str(driver), str(SCHED), str(home), tag, str(res), str(budget), str(total),
                                  *units], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=run_env)


def _box_names(home, sub):
    d = home / sub
    return {p.name for p in d.iterdir()} if d.is_dir() else set()


@pytest.mark.skipif(not __import__("shutil").which("flock"), reason="flock (util-linux) is on the box and the Linux runners")
def test_a_compile_unit_never_holds_memory_while_it_waits_for_the_build_lock(tmp_path):
    """cpc1, 2026-12-12 06:49-08:27 UTC: a job's compile units wrote their ledger entries and THEN waited in flock for
    the build lock, whose holder waited for that memory; 32 cores idle 1 h 40 min. Now a `lock` unit is admitted only
    with the lock taken in the same decision: while another process holds the lock, the compile unit has no ledger entry
    and no reservation, the job's other unit runs, and the compile runs once the lock is free."""
    import time
    home = tmp_path / "box"; home.mkdir()
    (home / "busy").write_text("1.0\n")
    gib = 1048576
    holder = subprocess.Popen(["flock", str(home / "build.lock"), "sleep", "4"])
    time.sleep(0.5)
    res, job = _sched_job(tmp_path, home, "A", 10 * gib, 12 * gib, f"abuild_1\tx\t{4 * gib}\tlock", f"aplain_2\tx\t{2 * gib}")
    plain_ran = False
    while holder.poll() is None:
        names = _box_names(home, "ledger")
        assert "A-abuild_1" not in names, names                         # no memory held while it waits for the lock
        assert not any("abuild" in n for n in _box_names(home, "reserve"))  # (SCHED_RESERVE_S=1: it would have reserved)
        plain_ran |= "A-aplain_2" in names
        time.sleep(0.1)
    out, _ = job.communicate(timeout=60)
    assert plain_ran, out
    assert "LOOP-END A" in out and "unbound" not in out, out
    assert (res / "rc" / "abuild_1").read_text().strip() == "0" and (res / "rc" / "aplain_2").read_text().strip() == "0"
    assert "waiting on the build lock" in out and "start abuild_1 (estimate 4.0 GiB, with the build lock" in out, out
    # the job released the lock when its compile ended, and left no state behind
    assert subprocess.run(["flock", "-n", str(home / "build.lock"), "true"]).returncode == 0
    assert not _box_names(home, "ledger") and not _box_names(home, "reserve") and not _box_names(home, "state")


@pytest.mark.skipif(not __import__("shutil").which("flock"), reason="flock (util-linux) is on the box and the Linux runners")
def test_the_build_lock_is_never_held_while_a_compile_waits_for_memory(tmp_path):
    """The other half of the rule: job B's compile does not fit beside job A's running unit, so B takes no lock while it
    waits (another job's compile that fits may build meanwhile); B builds with the lock once A's memory is free."""
    import time
    home = tmp_path / "box"; home.mkdir()
    (home / "busy").write_text("1.0\n")
    gib = 1048576
    res_a, a = _sched_job(tmp_path, home, "A", 10 * gib, 12 * gib, f"aplain_3\tx\t{8 * gib}")
    time.sleep(0.6)
    res_b, b = _sched_job(tmp_path, home, "B", 10 * gib, 12 * gib, f"blib_1\tx\t{9 * gib}\tlock")
    time.sleep(1.0)
    assert a.poll() is None and "A-aplain_3" in _box_names(home, "ledger")
    assert subprocess.run(["flock", "-n", str(home / "build.lock"), "true"]).returncode == 0  # B waits without the lock
    out_a, _ = a.communicate(timeout=60)
    out_b, _ = b.communicate(timeout=60)
    assert (res_a / "rc" / "aplain_3").read_text().strip() == "0"
    assert (res_b / "rc" / "blib_1").read_text().strip() == "0", out_b
    assert "with the build lock" in out_b and "DEADLOCK" not in out_a + out_b


@pytest.mark.skipif(not __import__("shutil").which("flock"), reason="flock (util-linux) is on the box and the Linux runners")
def test_two_stalled_jobs_print_deadlock_and_the_later_one_ends_red(tmp_path):
    """Lane w8-boxlock item 3: on cpc1 both jobs printed 'waiting on memory' once a minute for 1 h 40 min and nothing
    escalated. Two jobs with units queued and none running past SCHED_DEADLOCK_S: each prints a DEADLOCK line naming
    the other and the memory held; the job that began waiting later ends its waiting units with rc 76 (red, the line
    as their reason); the other keeps waiting and runs once the memory is free."""
    import time
    home = tmp_path / "box"; home.mkdir()
    (home / "busy").write_text("1.0\n")
    (home / "ledger").mkdir()
    gib = 1048576
    hog = subprocess.Popen(["sleep", "60"])  # a live entry holding the whole budget
    (home / "ledger" / "X-hog").write_text(f"{hog.pid} {10 * gib}\n")
    env = {"SCHED_DEADLOCK_S": "2"}
    res_a, a = _sched_job(tmp_path, home, "A", 10 * gib, 12 * gib, f"a1_1\tx\t{2 * gib}", env=env)
    time.sleep(1.0)
    res_b, b = _sched_job(tmp_path, home, "B", 10 * gib, 12 * gib, f"b1_1\tx\t{2 * gib}", env=env)
    out_b, _ = b.communicate(timeout=60)
    hog.kill(); hog.wait()
    out_a, _ = a.communicate(timeout=60)
    assert (res_b / "rc" / "b1_1").read_text().strip() == "76", out_b
    reason = (res_b / "notrun" / "b1_1").read_text()
    assert "DEADLOCK: job B" in reason and "job A" in reason and "X-hog 10.0 GiB" in reason, reason
    assert "this job ends its 1 waiting unit(s) with rc 76" in out_b, out_b
    assert (res_a / "rc" / "a1_1").read_text().strip() == "0", out_a   # the earlier job waited and ran
    assert "LOOP-END A" in out_a and "LOOP-END B" in out_b
    assert not _box_names(home, "state") and not _box_names(home, "reserve")


def _summary_verdict(tmp_path, text):
    # summary_verdict from cpu_central.sh, run alone over a summary as the box returns it (no box needed)
    src = CPC.read_text()
    start = src.index("summary_verdict() {")
    body = src[start:src.index("\n}\n", start) + 3]
    f = tmp_path / "summary.out"
    f.write_text(text)
    return subprocess.run(["bash", "-c", body + '\nsummary_verdict "$1" "$2"', "x", "cpc1-0009", str(f)],
                          capture_output=True, text=True, timeout=60)


def test_the_job_summary_names_the_flavor_and_cpu_it_ran_on():
    # audit of w370 (2026-12-15): the picker takes cpu5m and falls back to cpu3m without capacity
    # (devpods/cpc1.attempts.log 2026-12-15T16:08:58Z), and AGENTS.md part 3 reads times only beside the box they ran
    # on: `check` passes the box's flavor from its state (the GPU field), and the SUMMARY's source line names it with the
    # CPU model
    import re
    text = (ROOT / "tools/cpu_central.sh").read_text()
    line = next(ln for ln in text.splitlines() if "CPU_BOX_FLAVOR=" in ln)
    assert "jenv+=(--env" in line and '"${GPU:-}"' in line
    assert text.index("CPU_BOX_FLAVOR=") > text.index("    need_box\n", text.index("\ncheck)"))
    tr_set = re.search(r"tr -c '([^']*)' '_'", line).group(1)
    got = subprocess.run(["tr", "-c", tr_set, "_"], input="cpu cpu3m 32 vCPU 256 GB", capture_output=True, text=True)
    value = "CPU_BOX_FLAVOR=" + got.stdout
    assert value == "CPU_BOX_FLAVOR=cpu_cpu3m_32_vCPU_256_GB"
    assert re.fullmatch(r"[A-Z_][A-Z0-9_]*=[A-Za-z0-9_.,:/@+=%-]*", value)   # nvidia_central.sh env_kv_ok
    job = JOB.read_text()
    assert "flavor ${CPU_BOX_FLAVOR:-unknown}, CPU" in job and "'^model name' /proc/cpuinfo" in job


def test_the_tiers_reach_the_job_and_release_is_the_orchestrators(tmp_path):
    # lane w9-test-tiers: `check <sha>` is the affected tier by default; release only with MOJOLEARN_ORCHESTRATOR=1
    text = (ROOT / "tools/cpu_central.sh").read_text()
    assert 'tier=affected' in text and '--env "CPU_CHECK_TIER=$tier"' in text and "CPU_CHECK_SINCE=" in text
    got = run(tmp_path, "check", "HEAD", "release")
    assert got.returncode != 0 and "MOJOLEARN_ORCHESTRATOR=1" in got.stderr
    job = JOB.read_text()
    assert 'echo "verdict adapters: $(part_verdict' in job and "check_tiers.py select" in job
    # lane w26-evidence: THE EVIDENCE TABLE is the one store of verdicts (keys, plan before the units, update after)
    assert "verdict_table.py keys" in job and "verdict_table.py plan" in job and "verdict_table.py update" in job
    # the calls themselves (the header names both too): the plan before the scheduler runs any unit, the update after
    assert (job.index("python3 tools/ops/verdict_table.py plan") < job.index("\nsched_loop\n")
            < job.index("python3 tools/ops/verdict_table.py update"))
    assert "native_testsuite_cache.py verdicts" not in job and "check_tiers.py ran" not in job
    assert "check_tiers.py lib" in job and "MOJOLEARN_VERIFY_UNITS=" in job and "verdict_table.py last" in job
    assert "'verdict-table/*'" in job and "--unit-keys" in job
    for args in (["0" * 40, "native", "nonsense"],):
        got = run(tmp_path, *args, script=JOB)
        assert got.returncode == 2 and "usage" in got.stderr


def test_main_is_a_tier_and_only_the_release_takes_all(tmp_path):
    # lane w26-evidence: `check <sha> main` is the merge gate; --all (carry nothing) is the release's word only
    text = CPC.read_text()
    assert "affected|main|release) tier=$1" in text and '"CPU_CHECK_ALL=1"' in text
    got = run(tmp_path, "check", "HEAD", "affected", "--all")
    assert got.returncode != 0 and "--all is for the release tier" in got.stderr and no_box_rented(tmp_path)
    got = run(tmp_path, "check", "HEAD", "main", "--all")
    assert got.returncode != 0 and "--all is for the release tier" in got.stderr
    # `evidence <id>` writes nothing for a job that is not green (here: no box answers)
    got = run(tmp_path, "evidence", "cpc1-0001")
    assert got.returncode != 0 and "is not green" in got.stderr
    job = JOB.read_text()
    assert "affected|main|release) SUITE=all" in job


def test_summary_prints_compile_and_tools_verdicts_apart(tmp_path):
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    for part in ("compile", "native", "tools"):
        assert 'echo "verdict %s: $(part_verdict' % part in job
    text = ("# CPU box checks abcdef0123 suite all\n\nchecks: 400  passed: 395  failed: 5  not run: 0\n"
            "result: red: 5 failed, 0 not run\nverdict compile: green (40)\nverdict native: green (330)\n"
            "verdict tools: red: 5 of 30 failed, 0 not run\n\nJOBSTATUS done\n")
    got = _summary_verdict(tmp_path, text)
    lines = got.stdout.splitlines()
    assert got.returncode == 1, got.stderr
    assert "COMPILE cpc1-0009 abcdef0123 all: green (40)" in lines
    assert "TOOLS   cpc1-0009 abcdef0123 all: red: 5 of 30 failed, 0 not run" in lines
    assert lines[-1] == "RESULT cpc1-0009 abcdef0123 all: red: 5 failed, 0 not run (job done)"
    # a summary written by an older job script still decides; the parts say they are not in it
    old = text.replace("verdict compile: green (40)\n", "")
    got = _summary_verdict(tmp_path, old)
    assert any(l.startswith("COMPILE cpc1-0009 abcdef0123 all: not in this summary") for l in got.stdout.splitlines())


def test_the_jobs_own_end_decides_while_the_queue_still_says_running(tmp_path):
    # lane w590 (cpc1-0001, 2026-12-21: `summary` said pending (running) for two hours after the job's end): the box
    # sends the wrapper's recorded exit (JOBEND, persist.log `EXIT rc=N`) beside the queue's status; a summary written
    # and an exit recorded is the job's end
    text = ("# CPU box checks abcdef0123 suite all tier main\n\nchecks: 3  passed: 1  failed: 2  not run: 0\n"
            "result: red: 2 failed, 0 not run\nverdict compile: red: 2 of 3 failed, 0 not run\n\nJOBSTATUS running\n")
    got = _summary_verdict(tmp_path, text + "JOBEND 1\n")
    assert got.returncode == 1 and got.stdout.splitlines()[-1] == (
        "RESULT cpc1-0009 abcdef0123 all: red: 2 failed, 0 not run (job failed)"), got.stdout
    green = text.replace("passed: 1  failed: 2", "passed: 3  failed: 0").replace("result: red: 2 failed, 0 not run",
                                                                                 "result: green")
    got = _summary_verdict(tmp_path, green + "JOBEND 0\n")
    assert got.returncode == 0 and got.stdout.splitlines()[-1].endswith(": green (job done)"), got.stdout
    # no recorded exit: still pending, as before
    got = _summary_verdict(tmp_path, text)
    assert got.returncode == 2 and "pending (running)" in got.stdout
    # audit w590a: an ended job with no SUMMARY.md is ended (no summary), never pending
    got = _summary_verdict(tmp_path, "no SUMMARY.md yet in /r (job running)\nJOBSTATUS running\nJOBEND 2\n")
    assert got.returncode == 2 and got.stdout.splitlines()[-1].endswith(": no summary (job failed)"), got.stdout
    assert "pending" not in got.stdout
    src = CPC.read_text()
    box_side = src[src.index("cat > \"$TMPD/summary.sh\" <<'SUMMARY_EOF'"):src.index("\nSUMMARY_EOF\n")]
    assert 'EXIT rc=' in box_side and 'print "JOBEND " rc' in box_side
    # with no end seen on the box, R2's final manifest decides (r2_final), and `wait` is the one watcher
    assert 'r2_final "$JOB_N" "$(job_tag "$JOB_N")"' in src and "\nwait)\n" in src
    w = src[src.index("\nwait)\n"):]
    w = w[:w.index("\n    ;;\n")]
    assert 'bash "$ROOT/tools/cpu_central.sh" summary' in w and "CPC_WAIT_SECONDS:-60" in w and '[ "$rc" != 2 ]' in w
    assert "grep -q '^RESULT .*: pending (' \"$TMPD/wait.out\"" in w


def test_the_box_sends_jobend_only_once_the_final_upload_was_tried(tmp_path):
    # audit w590a: the wrapper writes `EXIT rc=N` and THEN uploads the final results; a verdict read at EXIT alone
    # could send the orchestrator to R2 before the results are there. JOBEND waits for the final upload's line
    src = CPC.read_text()
    start = src.index("cat > \"$TMPD/summary.sh\" <<'SUMMARY_EOF'\n") + len("cat > \"$TMPD/summary.sh\" <<'SUMMARY_EOF'\n")
    script = tmp_path / "summary.sh"
    script.write_text(src[start:src.index("\nSUMMARY_EOF\n")] + "\n")
    qd, res = tmp_path / "q", tmp_path / "res"
    (qd / "0009").mkdir(parents=True)
    res.mkdir()
    (qd / "0009" / "job.env").write_text(f"NOTE='[persist nvc-x: job.sh -> {res}]'\n")
    (qd / "0009" / "status").write_text("running\n")
    (qd / "0009" / "log").write_text("x\n")
    (res / "SUMMARY.md").write_text("# CPU box checks abcdef0123 suite all tier main\nresult: green\n")
    plog = res / "persist.log"

    def end_lines(log):
        plog.write_text(log)
        got = subprocess.run(["bash", str(script), str(qd), "0009"], capture_output=True, text=True, timeout=60)
        return [ln for ln in got.stdout.splitlines() if ln.startswith("JOB")]
    start_line = "2026-12-21T10:00:00Z START tag=nvc-x prefix=p pid=1 every=600s slots=4 expires=x cmd=bash job.sh\n"
    exit_line = "2026-12-21T10:55:00Z EXIT rc=1\n"
    final = "2026-12-21T10:56:00Z UPLOADED name=final.tgz seq=9 label=final bytes=10 sha256=ab pieces=1\n"
    assert end_lines(start_line) == ["JOBSTATUS running"]
    assert end_lines(start_line + exit_line) == ["JOBSTATUS running"]   # the final upload is still to come
    assert end_lines(start_line + exit_line + final) == ["JOBSTATUS running", "JOBEND 1"]
    kept = "2026-12-21T10:57:00Z KEPT-ACTIVE the final upload is retried by --flush-all\n"
    assert end_lines(start_line + exit_line + kept) == ["JOBSTATUS running", "JOBEND 1"]
    # a periodic upload before the exit is no final; a job that persists nothing ends at its EXIT
    periodic = final.replace("label=final", "label=periodic")
    assert end_lines(start_line + periodic + exit_line) == ["JOBSTATUS running"]
    off = "2026-12-21T10:00:00Z PERSIST-DISABLED no curl on this box: the command runs, nothing reaches R2\n"
    assert end_lines(off + start_line + exit_line.replace("rc=1", "rc=0")) == ["JOBSTATUS running", "JOBEND 0"]


def test_the_compile_tier_is_the_library_units_only(tmp_path):
    # lane w590: `check <sha> compile` is the library units and then stop; it takes no check option
    src = CPC.read_text()
    assert "compile) tier=compile; shift ;;" in src
    # audit w590a: a green compile tier records no evidence (a compile is never a passed check)
    ev = src[src.index("\nevidence)\n"):src.index("\nbuild)\n")]
    assert "tier compile' \"$TMPD/evidence-summary.out\"" in ev and "is a compile tier job" in ev
    # (the arm's own comment names verdict_table.py first: the refusal is ordered against the CALL, and the fetch)
    assert ev.index("is a compile tier job") < ev.index('python3 "$ROOT/tools/box_persist.py" fetch')
    assert ev.index("is a compile tier job") < ev.index('python3 "$ROOT/tools/ops/verdict_table.py"')
    got = run(tmp_path, "check", "HEAD", "compile", "--fast-pass")
    assert got.returncode != 0 and "--fast-pass is for a tier" in got.stderr and no_box_rented(tmp_path)
    got = run(tmp_path, "check", "HEAD", "compile", "--filter", "x_*")
    assert got.returncode != 0 and "the compile tier compiles the library units only" in got.stderr
    job = JOB.read_text()
    assert job.startswith("#!/bin/bash\n")
    assert "compile) SUITE=native ;;" in job and '[ "$TIER" != compile ] || { DO_NATIVE=0;' in job
    assert 'if [ "$TIER" = compile ]; then' in job and "THE STAGE ORDER" in job
    # the fast units start beside the host library and are stopped when it is red (audit w590a: the lane queued them
    # only after it passed, which lengthened a green job); the unit logs and the compile history leave the box
    assert "AFTER_LIB" not in job and "stop_fast_units() {" in job
    # ... so the compile tier writes the build-written sources before the queue (the fast builds use --no-generate)
    tier = job[job.index('if [ "$TIER" = compile ]; then\n'):job.index('elif [ "$TIER" != suite ]; then\n    if {')]
    assert tier.index("write_build_sources.sh cpu_box_checks_job") < tier.index('QUEUE+=("lib-cpu')
    assert 'stop_fast_units "not run: the host library is red' in job
    assert "'lib/*/*.log' 'compile_history.tsv'" in job and 'export MOJOLEARN_COMPILE_HISTORY="$BASE/compile_history.tsv"' in job
    assert 'NC_TS_LIB_RED="$([ "$LIB_QUEUED" = 1 ] && echo "$LIB_RED_FILE")"' in job
    for args in (["0" * 40, "native", "compile"],):
        got = run(tmp_path, *args, script=JOB)
        assert "usage" not in got.stderr


def test_keep_unit_logs_bounds_a_long_log_and_lists_every_failed_unit(tmp_path):
    # lane w590: every unit's compiler log into the results (bounded), and every failed unit with its first error
    job = JOB.read_text()
    fns = ""
    for name in ("keep_unit_logs() {", "failed_unit_lines() {"):
        start = job.index(name)
        fns += job[start:job.index("\n}\n", start) + 3]
    src, dst = tmp_path / "logs", tmp_path / "out"
    src.mkdir()
    (src / "front.log").write_text("".join(f"line {i}\n" for i in range(5000)))
    (src / "trees.log").write_text("err\n")
    (src / "old.log").write_text("an earlier job's\n")
    build = tmp_path / "lib-cpu.log"
    build.write_text("capi_split: front          rc=1    37s\n"
                     "capi_split: front did not compile: /x/logs/front.log\n"
                     "capi_split:   core/member_state_ops.mojo:93:37: error: import of 'member_host_adopt' is ambiguous\n"
                     "capi_split:   mojo: error: failed to parse the provided Mojo source module\n"
                     "capi_split: trees did not compile: /x/logs/trees.log\n"
                     "capi_split:   methods/doc_parallel_boosting.mojo:6254:93: error: invalid call\n"
                     "capi_split: meta did not compile: /x/logs/meta.log\n"
                     "capi_split: REFUSING: unit prep was built from code shared with the front\n")
    got = subprocess.run(["bash", "-c", fns + f'keep_unit_logs "{src}" "{dst}" front trees\n'
                          f'failed_unit_lines "{build}" host-identical'], capture_output=True, text=True, timeout=60)
    assert got.returncode == 0, got.stderr
    assert sorted(p.name for p in dst.iterdir()) == ["front.log", "trees.log"]
    kept = (dst / "front.log").read_text().splitlines()
    assert kept[0].startswith("# front.log: 5000 lines; kept the first 2000 and the last 2000")
    assert kept[1] == "line 0" and kept[-1] == "line 4999" and len(kept) == 4002
    assert got.stdout.splitlines() == [
        "  - unit front: core/member_state_ops.mojo:93:37: error: import of 'member_host_adopt' is ambiguous "
        "(lib/host-identical/front.log)",
        "  - unit trees: methods/doc_parallel_boosting.mojo:6254:93: error: invalid call (lib/host-identical/trees.log)",
        "  - unit meta: no error line in its log (lib/host-identical/meta.log)"]


def _lost_box(tmp_path, gone=True, answer=True):
    """cpc1 as the Mac keeps it after the 2026-12-13 loss: the retired state dir with the watcher's GONE and last lease
    answer (job 0105 running, 0106 not yet submitted), and the submit records of jobs 0104, 0105 and 0106."""
    d = tmp_path / "devpods" / "cpc1.down-20261213T044515Z"
    w = d / "watch-1797004877"
    w.mkdir(parents=True)
    if gone:
        (d / "GONE").write_text("2026-12-13T04:45:15Z gone per the RunPod API (not deleted by this watcher)\n")
    if answer:
        (w / "last_lease.txt").write_text(
            "2026-12-13T04:20:15Z LEASE OK deadline=1797142949 now=1797135615 grace=15 backstop=alive "
            "dispatcher=alive closing=no jobs=0105:running,slot0:held\n")
    for n, tag in (("0104", "nvc-cpuchk-20261213T001605Z-f5b50b"), ("0105", "nvc-cpuchk-20261213T033433Z-f27754"),
                   ("0106", "nvc-cpuchk-20261213T042644Z-4a0bf6")):
        p = tmp_path / "persist" / tag
        p.mkdir(parents=True)
        (p / "job.txt").write_text(f"cpc1-{n}\tcpuchk\ttools/ops/cpu_box_checks_job.sh\t/root/x/{tag}\n")


def test_a_lost_box_says_when_and_what_its_jobs_were(tmp_path):
    # lane w52-lease: cpc1 was deleted with job 0106 queued and `status` / `summary` said only "not up"
    _lost_box(tmp_path)
    got = run(tmp_path, "status")
    assert got.returncode == 2, got.stderr
    assert "box cpc1 is not up: deleted 2026-12-13T04:45:15Z (gone per the RunPod API" in got.stdout
    assert "work in its queue then: 0105:running,slot0:held" in got.stdout
    # submitted after the last answer: queued when the box went
    got = run(tmp_path, "summary", "0106")
    assert got.returncode == 1, got.stdout + got.stderr
    assert ("RESULT cpc1-0106 ?: lost: box cpc1 deleted 2026-12-13T04:45:15Z while job cpc1-0106 was queued "
            "(submitted 2026-12-13T04:26:44Z, after the last lease answer)") in got.stdout
    assert "results tag nvc-cpuchk-20261213T042644Z-4a0bf6" in got.stdout
    # running at the last answer
    got = run(tmp_path, "summary", "cpc1-0105")
    assert got.returncode == 1 and "while job cpc1-0105 was running (state at 2026-12-13T04:20:15Z)" in got.stdout
    # ended before the last answer: its results are in R2
    got = run(tmp_path, "summary", "0104")
    assert got.returncode == 2 and "the job was not in its queue at 2026-12-13T04:20:15Z" in got.stdout
    for cmd in (["status", "0106"], ["log", "0106"], ["cancel", "0106"]):
        got = run(tmp_path, *cmd)
        assert got.returncode == 1 and "lost: box cpc1 deleted" in got.stdout, (cmd, got.stdout, got.stderr)
    # a box command that needs the box still refuses as before
    got = run(tmp_path, "check", "HEAD")
    assert got.returncode != 0 and "the CPU check box is not up" in got.stderr


def test_a_lost_box_from_before_the_records_still_says_what_it_can(tmp_path):
    _lost_box(tmp_path, gone=False, answer=False)
    got = run(tmp_path, "summary", "0106")
    assert "box cpc1 is not up: deleted 20261213T044515Z (retired, reason not recorded" in got.stdout
    assert "no lease answer recorded" in got.stdout
    assert got.returncode == 1 and "was queued (submitted 2026-12-13T04:26:44Z, after the last lease answer)" in got.stdout


def test_the_watcher_records_its_reason_before_the_move_and_the_last_lease_answer():
    src = (ROOT / "tools/nvidia_central.sh").read_text()
    body = src[src.index("cat > \"$w/watch.sh\" <<'WATCH'"):src.index("\nWATCH\n")]
    retire = next(l for l in body.splitlines() if l.startswith("retire()"))
    assert retire.index('log "state retired') < retire.index('mv "@D@"') and '> "@D@/GONE"' in retire
    assert 'last "$out"' in body and "last_lease.txt" in body
    # a pod that answers with work in its queue is not deleted for a BAD lease until @BADMAX@ rounds
    assert "the queue has work" in body and "@BADMAX@" in body


def test_a_check_waits_while_up_brings_the_records_back(tmp_path):
    # lane w976: round r50's check was queued 8 minutes before `up` had shipped the compile history, so the job planned
    # every library as never measured. The function itself, over a live, a finished and a dead `up`
    text = CPC.read_text()
    body = text[text.index("wait_restored() {"):text.index("\n}\n", text.index("wait_restored() {")) + 3]
    home = tmp_path / "cpc"
    (home / "restoring").mkdir(parents=True)
    mark = home / "restoring" / "cpc1"
    script = f'set -euo pipefail\nNVC_HOME={home}; CPC_KEY=cpc1\nsay() {{ echo "$*"; }}\n{body}wait_restored; echo queued\n'

    def waited(**extra):
        got = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                             env=dict(os.environ, **extra))
        assert got.returncode == 0, got.stderr
        return got.stdout.splitlines()
    assert waited() == ["queued"]                                   # no `up` under way
    mark.write_text("999999999\n")
    assert waited() == ["queued"]                                   # an `up` that died left its mark
    up = subprocess.Popen(["sleep", "60"])
    try:
        mark.write_text(f"{up.pid}\n")
        got = waited(CPC_RESTORE_WAIT_S="1")
        assert got[0].startswith("cpc1: `up` (pid ") and "queued without them" in got[1] and got[2] == "queued"
        done = subprocess.Popen(["bash", "-c", 'sleep 1; rm "$1"', "_", str(mark)])
        assert [ln for ln in waited() if "WARNING" in ln] == [] and not mark.exists()
        done.wait()
    finally:
        up.kill()
        up.wait()
    # the mark is there before the box can be seen and goes after the records are shipped; a check waits before it plans
    start = text.index('echo $$ > "$NVC_HOME/restoring/$CPC_KEY"')
    assert start < text.index('"$DEVPOD" up "$CPC_KEY"') < text.index("    restore_ship || say") \
        < text.index('rm -f "$NVC_HOME/restoring/$CPC_KEY"')
    assert text.index("\n    wait_restored\n") < text.index('plan_cap "$sha" "$tier"')


def test_restore_picks_the_newest_persisted_table_release_record_and_peaks(tmp_path):
    # lane w52-lease: what a lost box took with it comes back at `up` from the newest persisted jobs (already fetched
    # here into $NVC_HOME/restore/<tag>, so no R2 call): the newest job with each part wins, a job without it is skipped
    tags = ["nvc-cpuchk-20261213T042644Z-4a0bf6", "nvc-cpuchk-20261213T033433Z-f27754",
            "nvc-cpuchk-20261212T235034Z-f11019", "nvc-cpuchk2-20261213T050000Z-aaaaaa"]
    for age, tag in enumerate(tags):
        p = tmp_path / "persist" / tag
        p.mkdir(parents=True)
        (p / "job.txt").write_text(f"x\t{tag.split('-')[1]}\tjob\t/r\n")
        os.utime(p / "job.txt", (2_000_000_000 - age * 60, 2_000_000_000 - age * 60))
        (tmp_path / "cpc" / "restore" / tag / "final").mkdir(parents=True)
    newest, middle, oldest, other_lane = (tmp_path / "cpc" / "restore" / t / "final" for t in tags)
    (middle / "verdict-table" / "table").mkdir(parents=True)
    (middle / "verdict-table" / "table" / "verdicts.tsv").write_text("name\tkey\tverdict\nx\tk\tpass\n")
    (middle / "peaks.tsv").write_text("lib-cpu\t13000000\n")
    (oldest / "tiers").mkdir()
    (oldest / "tiers" / "last-release.json").write_text('{"sha": "db8f6e070a"}')
    (oldest / "peaks.tsv").write_text("older\t1\n")
    (other_lane / "peaks.tsv").write_text("cpc2's\t1\n")   # another box's lane is never taken
    # lane w590: the library units' compile history (their measured peaks) comes back too, the newest that has one
    (newest / "compile_history.tsv").write_text("target\tmode\tunit\n")
    (other_lane / "compile_history.tsv").write_text("cpc2's\n")
    # audit w645a: the staging a job measured comes back beside the history, from the jobs already read for the rest
    (middle / "plan_staging_s").write_text("400 70\n")
    # audit w670a: the record of the check programs' compiles comes back too (round 6's stayed on the deleted box)
    (oldest / "compile-costs.tsv").write_text("cpu/front\tgroup\tstats\t455\t510000\ta,b\n")
    (other_lane / "compile-costs.tsv").write_text("cpc2's\n")
    got = run(tmp_path, "restore", "--dry-run", MOJOLEARN_ORCHESTRATOR="1")
    assert got.returncode == 0, got.stderr
    assert got.stdout.splitlines() == [f"table {middle}/verdict-table/table", f"release {oldest}/tiers/last-release.json",
                                       f"peaks {middle}/peaks.tsv", f"history {newest}/compile_history.tsv",
                                       f"staging {middle}/plan_staging_s", f"costs {oldest}/compile-costs.tsv"], got.stdout
    # lane w645: a box whose lane has no job yet takes the compile history of any CPU box's newest job (and the staging
    # that job measured: none here), nothing else
    got = run(tmp_path, "--box", "cpc3", "restore", "--dry-run", MOJOLEARN_ORCHESTRATOR="1")
    assert got.returncode == 0, got.stderr
    assert got.stdout.splitlines() == ["table -", "release -", "peaks -", f"history {newest}/compile_history.tsv",
                                       "staging -", "costs -"], got.stdout
    # nothing persisted: every part says so
    got = run(tmp_path, "restore", "--dry-run", MOJOLEARN_ORCHESTRATOR="1", MOJOLEARN_PERSIST_HOME=str(tmp_path / "none"))
    assert got.returncode == 0 and got.stdout.splitlines() == ["table -", "release -", "peaks -", "history -",
                                                               "staging -", "costs -"], got.stdout
