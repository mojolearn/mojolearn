# SPDX-License-Identifier: Apache-2.0
"""Hot Aisle as the release's second AMD box (lane hotaisle-restore-1, 2026-12-01). Nothing here rents or reaches
the network: the Hot Aisle API is a local stand-in on 127.0.0.1.

1. the stock parse (tools/hotaisle_api.py): only a 1x MI300X VM is stock; any other model or count is refused by name
2. tools/hotaisle_amd.sh stock against the stand-in: STOCK exit 0, nothing free exit 3, an API error exit 1
3. tools/hotaisle_amd.sh down: ARCHIVE FIRST (a failed archive deletes nothing), another's VM is refused
4. tools/amd_stock.sh: one line per provider, exit 0 with any stock, 3 with none

(lane verify-in-core round 3, sub-lane T3, 2026-12-08: section 5, tools/release.py's old step graph driving the AMD
box (rental order, keeper, boxes-down, box-stock, the column route, the old gate job's box wrapper), is gone: the
command line runs tools/release_capi.py, and the old graph's fake-box harness and the old gate job are deleted.)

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
import hotaisle_api as HA  # noqa: E402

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
