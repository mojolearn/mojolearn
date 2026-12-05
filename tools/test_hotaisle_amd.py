# SPDX-License-Identifier: Apache-2.0
"""Hot Aisle as the release's second AMD box (lane hotaisle-restore-1, 2026-12-01). Nothing here rents or reaches
the network: the Hot Aisle API is a local stand-in on 127.0.0.1, the box wrappers behind tools/release.py are fakes.

1. the stock parse (tools/hotaisle_api.py): only a 1x MI300X VM is stock; any other model or count is refused by name
2. tools/hotaisle_amd.sh stock against the stand-in: STOCK exit 0, nothing free exit 3, an API error exit 1
3. tools/hotaisle_amd.sh down: ARCHIVE FIRST (a failed archive deletes nothing), another's VM is refused
4. tools/amd_stock.sh: one line per provider, exit 0 with any stock, 3 with none
5. tools/release.py: the provider order (DigitalOcean, then Hot Aisle; do|hotaisle pins one) for the rental, the
   keeper's renewal, boxes-down and the box-stock step; the column route refuses hotaisle; the gate's wrapper

    PYTHONPATH=bindings .pixi/envs/test/bin/python -m pytest tools/test_hotaisle_amd.py -q
"""
import json
import os
import pathlib
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import hotaisle_api as HA  # noqa: E402
import release  # noqa: E402
import test_release_no_hands as NH  # noqa: E402

KEY = "hotaisle-test-key-0b9d44c7e1"
TEAM = "andrews-team"
ONE = {"Quantity": 2, "OnDemandPrice": 299, "MinimumReservationMinutes": 60,
       "Specs": {"cpu_cores": 13, "gpus": [{"count": 1, "model": "MI300X"}]}}
TWO = {"Quantity": 1, "OnDemandPrice": 598, "MinimumReservationMinutes": 60,
       "Specs": {"cpu_cores": 26, "gpus": [{"count": 2, "model": "MI300X"}]}}
OTHER = {"Quantity": 3, "OnDemandPrice": 250, "Specs": {"cpu_cores": 13, "gpus": [{"count": 1, "model": "MI355X"}]}}


# ---------------------------------------------------------------- 1. the stock parse
def test_a_one_or_two_gpu_mi300x_vm_is_stock_the_cheapest_first():
    offer, why = HA.pick([TWO, OTHER, ONE])
    assert offer is ONE and why == ""
    offer, why = HA.pick([OTHER, TWO])      # 2026-12-01: the only AMD machine anywhere was the 2x VM
    assert offer is TWO and why == ""
    assert HA.stock_line([TWO])[0] == 0
    rc, line = HA.stock_line([ONE])
    assert rc == 0 and line.startswith("STOCK amd 1x-MI300X-VM hotaisle $2.99/h min-billed=60min")


def test_another_model_or_count_is_refused_by_name_and_null_is_nothing_free():
    four = dict(TWO, Specs={"cpu_cores": 52, "gpus": [{"count": 4, "model": "MI300X"}]})
    offer, why = HA.pick([OTHER, four])
    assert offer is None and "refused" in why and "1x MI355X" in why and "4x MI300X" in why
    assert HA.stock_line([OTHER])[0] == 3
    assert HA.pick(None)[0] is None and "null" in HA.pick(None)[1]
    assert "quantity 0" in HA.pick([dict(ONE, Quantity=0)])[1]
    mixed = {"Quantity": 1, "OnDemandPrice": 1, "Specs": {"gpus": [{"count": 1, "model": "MI300X"},
                                                                     {"count": 1, "model": "MI325X"}]}}
    assert HA.pick([mixed])[0] is None


def test_the_billing_minimum_is_the_offerings_else_eight_hours():
    no_min = {k: v for k, v in ONE.items() if k != "MinimumReservationMinutes"}
    assert "min-billed=480min" in HA.stock_line([no_min])[1]
    assert HA.stock_line([dict(ONE, OnDemandPrice=0)])[0] == 3   # a lease that cannot be priced is no stock


# ---------------------------------------------------------------- the API stand-in
class Cloud:
    def __init__(self):
        self.available = [ONE]
        self.available_code = 200
        self.vms = {}
        self.log = []

    def handler(self):
        c = self
        base = "/api/teams/%s/virtual_machines/" % TEAM

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj=None):
                body = json.dumps(obj).encode() if obj is not None else b""
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _route(self, method):
                c.log.append("%s %s" % (method, self.path))
                if self.path == "/mark-archive":
                    return self._send(200, {})
                if self.headers.get("Authorization") != "Token " + KEY:
                    return self._send(401, {"detail": "bad token"})
                p = self.path.split("?")[0]
                if p == base + "available/":
                    return self._send(c.available_code, c.available)
                if p == base and method == "GET":
                    return self._send(200, list(c.vms.values()))
                if p.startswith(base):
                    ref = p[len(base):].strip("/").split("/")[0]
                    vm = c.vms.get(ref)
                    if vm is None:
                        return self._send(404, {"detail": "not found"})
                    if method == "DELETE":
                        del c.vms[ref]
                        return self._send(204)
                    return self._send(200, vm)
                return self._send(404, {"detail": "no route"})

            def do_GET(self):
                self._route("GET")

            def do_DELETE(self):
                self._route("DELETE")

        return H


@pytest.fixture
def cloud(tmp_path):
    c = Cloud()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), c.handler())
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    c.url = "http://127.0.0.1:%d" % srv.server_address[1]
    key = tmp_path / "key"
    key.write_text(KEY + "\n")
    key.chmod(0o600)
    c.env = dict(os.environ, MOJOLEARN_HOTAISLE_API=c.url + "/api", MOJOLEARN_HOTAISLE_KEY_FILE=str(key),
                 MOJOLEARN_HOTAISLE_POLL_SECONDS="0", MOJOLEARN_HOTAISLE_VERIFY_SECONDS="5",
                 MOJOLEARN_HOTAISLE_STATE=str(tmp_path / "ha-state"), TMPDIR=str(tmp_path))
    yield c
    srv.shutdown()


def sh(args, env, **kw):
    return subprocess.run(["bash", str(ROOT / "tools" / args[0])] + args[1:], env=env, capture_output=True,
                          text=True, timeout=120, **kw)


# ---------------------------------------------------------------- 2. stock against the stand-in
def test_stock_is_read_only_and_says_stock_none_or_error(cloud):
    p = sh(["hotaisle_amd.sh", "stock"], cloud.env)
    assert p.returncode == 0 and p.stdout.startswith("STOCK amd 1x-MI300X-VM") and "min-billed=60min" in p.stdout
    cloud.available = None
    p = sh(["hotaisle_amd.sh", "stock"], cloud.env)
    assert p.returncode == 3 and p.stdout.startswith("NO-STOCK amd: hotaisle:")
    cloud.available = [OTHER]
    p = sh(["hotaisle_amd.sh", "stock"], cloud.env)
    assert p.returncode == 3 and "refused" in p.stdout and "MI355X" in p.stdout
    cloud.available_code = 500
    p = sh(["hotaisle_amd.sh", "stock"], cloud.env)
    assert p.returncode == 1 and "not a stock answer" in p.stderr
    assert all(m.startswith("GET ") for m in cloud.log)                    # GETs only
    assert all(KEY not in x for x in (p.stdout, p.stderr))


# ---------------------------------------------------------------- 3. down: archive first
def held_vm(cloud, tmp_path, desc="mojolearn:release-0.9.0:gate-amd-abc:20261201T000000Z", archive_rc=0):
    s = tmp_path / "ha-state"
    s.mkdir(exist_ok=True)
    (s / "state.env").write_text(
        "PROVIDER=hotaisle\nVM_REF=vm-1\nVM_NAME=enc1\nIP=127.0.0.1\nPORT=2222\nSSH_TARGET='-p 2222 root@127.0.0.1'\n"
        "DESC=mojolearn:release-0.9.0:gate-amd-abc:20261201T000000Z\nRENTAL_OWNER=release-0.9.0\n")
    cloud.vms["vm-1"] = {"deployment_id": "vm-1", "name": "enc1", "description": desc}
    fake = tmp_path / "archive.sh"
    fake.write_text("#!/bin/bash\ncurl -s -o /dev/null '%s/mark-archive'\necho \"$@\" > '%s/archive.args'\nexit %d\n"
                    % (cloud.url, tmp_path, archive_rc))
    return dict(cloud.env, MOJOLEARN_HOTAISLE_BOX_ARCHIVE=str(fake))


def test_down_archives_before_the_delete_and_verifies_gone(cloud, tmp_path):
    env = held_vm(cloud, tmp_path)
    p = sh(["hotaisle_amd.sh", "down"], env)
    assert p.returncode == 0, p.stderr
    order = [m for m in cloud.log if m == "GET /mark-archive" or m.startswith("DELETE ")]
    assert order[0] == "GET /mark-archive" and order[1].startswith("DELETE /api/teams/%s/virtual_machines/vm-1/" % TEAM)
    assert "force=true" in order[1] and "vm-1" not in cloud.vms
    assert (tmp_path / "archive.args").read_text().split() == ["hotaisle-amd-vm-1", "-p", "2222", "root@127.0.0.1"]
    assert not (tmp_path / "ha-state").exists() and list(tmp_path.glob("ha-state.down-*"))


def test_a_failed_archive_deletes_nothing(cloud, tmp_path):
    env = held_vm(cloud, tmp_path, archive_rc=1)
    p = sh(["hotaisle_amd.sh", "down"], env)
    assert p.returncode != 0 and "archive failed" in p.stderr and "not deleting" in p.stderr
    assert not any(m.startswith("DELETE") for m in cloud.log) and "vm-1" in cloud.vms
    assert (tmp_path / "ha-state" / "state.env").is_file()


def test_down_refuses_another_owners_vm_and_another_description(cloud, tmp_path):
    env = held_vm(cloud, tmp_path)
    p = sh(["hotaisle_amd.sh", "down"], dict(env, MOJOLEARN_RENTAL_OWNER="someone-else"))
    assert p.returncode != 0 and "belongs to" in p.stderr and not cloud.log
    env = held_vm(cloud, tmp_path, desc="mojolearn:other-lane:x:20261130T000000Z")
    p = sh(["hotaisle_amd.sh", "down"], dict(env, MOJOLEARN_DOWN_NO_ARCHIVE="1"))
    assert p.returncode != 0 and "REFUSED" in p.stdout + p.stderr
    assert not any(m.startswith("DELETE") for m in cloud.log) and "vm-1" in cloud.vms


def test_up_is_orchestrator_only_and_needs_owner_and_task(cloud, tmp_path):
    env = {k: v for k, v in cloud.env.items() if k not in ("MOJOLEARN_ORCHESTRATOR", "MOJOLEARN_RENTAL_OWNER",
                                                          "MOJOLEARN_RENTAL_TASK")}
    p = sh(["hotaisle_amd.sh", "up", "60"], env)
    assert p.returncode != 0 and "ORCHESTRATOR ONLY" in p.stderr
    p = sh(["hotaisle_amd.sh", "up", "60"], dict(env, MOJOLEARN_ORCHESTRATOR="1"))
    assert p.returncode != 0 and "MOJOLEARN_RENTAL_OWNER" in p.stderr
    assert not cloud.log                                                   # refused before any call


# ---------------------------------------------------------------- 4. tools/amd_stock.sh
def test_amd_stock_prints_one_line_per_provider(cloud, tmp_path):
    env = dict(cloud.env, MOJOLEARN_AMD_STOCK_DO='echo "NO-STOCK amd: none of gpu-mi300x1-192gb is in stock"; exit 3',
               MOJOLEARN_RUNPOD_KEY_FILE=str(tmp_path / "no-runpod-key"))
    p = subprocess.run(["bash", str(ROOT / "tools/amd_stock.sh")], env=env, capture_output=True, text=True, timeout=60)
    lines = p.stdout.splitlines()
    assert p.returncode == 0 and len(lines) == 3
    assert lines[0] == "NO-STOCK digitalocean: none of gpu-mi300x1-192gb is in stock"
    assert lines[1].startswith("STOCK hotaisle 1x-MI300X-VM hotaisle $2.99/h min-billed=60min")
    assert lines[2].startswith("NO-STOCK runpod: error: no key file")
    cloud.available = None
    p = subprocess.run(["bash", str(ROOT / "tools/amd_stock.sh")], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 3 and p.stdout.splitlines()[1].startswith("NO-STOCK hotaisle: the listing is empty")


# ---------------------------------------------------------------- 5. tools/release.py
class Both(NH.Boxes):
    """NH.Boxes plus a fake tools/hotaisle_amd.sh; DigitalOcean's `up` answers `do_rc`."""
    def __init__(self, tmp_path, monkeypatch, do_rc=0):
        super().__init__(tmp_path, monkeypatch)
        self.ha_state = tmp_path / "ha-state"
        monkeypatch.setenv("MOJOLEARN_RELEASE_HOTAISLE_AMD", "fake/hotaisle_amd.sh")
        monkeypatch.setenv("MOJOLEARN_HOTAISLE_STATE", str(self.ha_state))
        self.do_rc = do_rc

    def runner(self, cmd, env, log, detach=False):
        c = [str(x) for x in cmd]
        if c[:3] == ["bash", "fake/do_amd_steward.sh", "up"] and self.do_rc:
            self.calls.append((c, dict(env or {})))
            return self.do_rc
        if c[:2] == ["bash", "fake/hotaisle_amd.sh"]:
            self.calls.append((c, dict(env or {})))
            if c[2] == "up":
                self.ha_state.mkdir(parents=True, exist_ok=True)
                (self.ha_state / "state.env").write_text("PROVIDER=hotaisle\nVM_REF=vm-7\nPRICE=2.99\n")
            if c[2] == "down":
                (self.ha_state / "state.env").unlink()
            return 0
        return super().runner(cmd, env, log, detach)


def amd_release(tmp_path, monkeypatch, do_rc=0, **kw):
    monkeypatch.setenv("MOJOLEARN_ORCHESTRATOR", "1")
    boxes = Both(tmp_path, monkeypatch, do_rc=do_rc)
    r = NH.make(tmp_path, runner=boxes.runner, **kw)
    r.box_popen = boxes.popen
    monkeypatch.setattr(r, "gate_ok", lambda vendor: (False, "no gate report"))
    monkeypatch.setattr(r, "source_checkout", lambda create=True: tmp_path / "src")
    monkeypatch.setattr(r, "ready_to_rent", lambda needs: [])
    monkeypatch.setattr(r, "keep_boxes", lambda: None)
    r.selected = ["gate-boxes", "gate-amd", "boxes-down"]
    return r, boxes


def test_auto_walks_digitalocean_then_hot_aisle_with_labels(tmp_path, monkeypatch):
    r, boxes = amd_release(tmp_path, monkeypatch, do_rc=1)
    out = r.amd_box_up()
    assert boxes.verbs() == ["fake/do_amd_steward.sh up", "fake/hotaisle_amd.sh up"]
    env = boxes.calls[1][1]
    assert env["MOJOLEARN_RENTAL_OWNER"] == "release-" + NH.VERSION and env["MOJOLEARN_ORCHESTRATOR"] == "1"
    assert env["MOJOLEARN_RENTAL_TASK"] == "gate-amd-" + NH.COMMIT[:12]
    held = r.state["boxes"]["amd"]
    assert held["provider"] == "hotaisle" and held["droplet"] == "vm-7" and held["rented"] is True
    assert out == "AMD Hot Aisle VM vm-7 rented"
    assert r.box_alive("amd", held) and r.label_device("amd") == "mi300x"
    # the keeper renews and boxes-down takes down through the Hot Aisle wrapper
    keeper = release.BoxKeeper(r)
    held["lease_extended_at"] = 0
    keeper.renew_amd(held)
    assert boxes.verbs()[-1] == "fake/hotaisle_amd.sh extend"
    monkeypatch.setattr(r, "settle_measure_smoke", lambda *a: None)
    r.step_boxes_down()
    assert boxes.verbs()[-1] == "fake/hotaisle_amd.sh down"
    assert boxes.calls[-1][1]["MOJOLEARN_RENTAL_OWNER"] == "release-" + NH.VERSION


def test_auto_takes_digitalocean_first_and_never_asks_hot_aisle(tmp_path, monkeypatch):
    r, boxes = amd_release(tmp_path, monkeypatch)
    assert r.amd_box_up() == "AMD droplet 555 rented"
    assert boxes.verbs() == ["fake/do_amd_steward.sh up"] and r.state["boxes"]["amd"]["provider"] == "do"
    assert r.label_device("amd") == "mi325x"            # DigitalOcean keeps its default label


def test_a_pinned_provider_is_the_only_one_asked(tmp_path, monkeypatch):
    r, boxes = amd_release(tmp_path, monkeypatch, do_rc=1, amd_provider="do")
    with pytest.raises(release.StepFailed, match="no AMD box from do: do:"):
        r.amd_box_up()
    assert boxes.verbs() == ["fake/do_amd_steward.sh up"]
    r, boxes = amd_release(tmp_path / "b", monkeypatch, amd_provider="hotaisle")
    r.amd_box_up()
    assert boxes.verbs() == ["fake/hotaisle_amd.sh up"]


def test_both_refusing_makes_amd_owed_not_a_stop(tmp_path, monkeypatch):
    r, boxes = amd_release(tmp_path, monkeypatch, do_rc=1)
    real = boxes.runner

    def no_hotaisle(cmd, env, log, detach=False):
        if [str(c) for c in cmd][:3] == ["bash", "fake/hotaisle_amd.sh", "up"]:
            boxes.calls.append(([str(c) for c in cmd], dict(env or {})))
            return 1
        return real(cmd, env, log, detach)
    r.runner = no_hotaisle
    r.step_gate_boxes()
    why = r.state["box_owed"]["amd"]["why"]
    assert "do:" in why and "hotaisle:" in why


def test_an_adopted_hot_aisle_vm_is_extended_not_rented(tmp_path, monkeypatch):
    r, boxes = amd_release(tmp_path, monkeypatch)
    boxes.ha_state.mkdir(parents=True)
    (boxes.ha_state / "state.env").write_text("PROVIDER=hotaisle\nVM_REF=vm-9\n")
    out = r.amd_box_up()
    assert boxes.verbs() == ["fake/hotaisle_amd.sh extend"] and out == "AMD Hot Aisle VM vm-9 adopted (already up)"


def test_box_stock_asks_digitalocean_then_hot_aisle(tmp_path, monkeypatch):
    real = subprocess.run
    for provider, want_calls, owed in (("auto", ["do", "ha"], False), ("do", ["do"], True)):
        r = NH.make(tmp_path / provider, amd_provider=provider)
        r.selected = ["gate-amd"]
        monkeypatch.setattr(r, "gate_ok", lambda vendor: (False, "no gate report"))
        monkeypatch.setattr(r, "single", lambda: False)
        monkeypatch.setattr(r, "STOCK_CHECKS", {"nvidia": ["nv"], "amd": ["do"], "amd-hotaisle": ["ha"]})
        calls = []

        def stock(cmd, **kw):
            if cmd[0] not in ("do", "ha", "nv"):
                return real(cmd, **kw)
            calls.append(cmd[0])
            if cmd[0] == "do":
                return subprocess.CompletedProcess(cmd, 3, "NO-STOCK amd: none of gpu-mi300x1-192gb\n", "")
            return subprocess.CompletedProcess(cmd, 0, "STOCK amd 1x-MI300X-VM hotaisle $2.99/h min-billed=60min\n", "")
        monkeypatch.setattr(release.subprocess, "run", stock)
        out = r.step_box_stock()
        assert calls == want_calls
        assert ("stock_owed" in r.state) is owed
        if not owed:
            assert "STOCK amd 1x-MI300X-VM" in out


def test_the_column_route_refuses_hot_aisle_and_the_build_leg_ignores_it(tmp_path, monkeypatch):
    r = NH.make(tmp_path, amd_provider="hotaisle")
    with pytest.raises(release.StepFailed, match="no Hot Aisle route"):
        r.column_amd_provider()
    monkeypatch.setenv("MOJOLEARN_AMD_PROVIDER", "hotaisle")
    assert release.amd_build_want(NH.args()) == "auto"
    assert release.release_parser().parse_args(["0.9.0"]).amd_provider == "hotaisle"


def test_the_gate_job_takes_only_a_known_amd_wrapper():
    import release_gate as RG
    assert RG.box_wrapper("amd") == "tools/do_amd_steward.sh"
    assert RG.box_wrapper("amd", "tools/hotaisle_amd.sh") == "tools/hotaisle_amd.sh"
    assert RG.JobRef("amd", "tools/hotaisle_amd.sh").wrapper == "tools/hotaisle_amd.sh"
    for vendor, bad in (("amd", "tools/other.sh"), ("nvidia", "tools/hotaisle_amd.sh")):
        with pytest.raises(SystemExit):
            RG.box_wrapper(vendor, bad)
