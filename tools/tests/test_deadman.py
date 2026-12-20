# SPDX-License-Identifier: Apache-2.0
"""THE ONE DEAD-MAN of every rented box (tools/deadman_lib.sh, tools/deadman.sh; Andrew, 2026-12-19). Real processes
on this machine, no provider, no network: a kill script here only writes a file. Each case has its own temporary
state and list, so the cases run in parallel (pytest -n)."""
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "tools" / "deadman_lib.sh"
CLI = ROOT / "tools" / "deadman.sh"
RENT_TOOLS = ("dev_pod.sh", "do_amd_steward.sh", "hotaisle_amd.sh", "hotaisle_vm_lib.sh", "do_extra_leg.sh",
              "runpod_cpu_leg.sh", "nvidia_central.sh")


def env_of(tmp_path, **more):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MOJOLEARN_")}
    env.update(MOJOLEARN_DEADMAN_HOME=str(tmp_path / "list"), MOJOLEARN_DEADMAN_POLL="1", LIB=str(LIB),
               S=str(tmp_path / "state"), **more)
    return env


def bash(script, env, check=True):
    got = subprocess.run(["bash", "-c", 'set -u; . "$LIB"\n' + script], env=env, capture_output=True, text=True,
                         timeout=60)
    assert not check or got.returncode == 0, got.stdout + got.stderr
    return got


def kill_script(tmp_path):
    """A kill script that only says it ran."""
    path = tmp_path / "kill.sh"
    path.write_text('#!/bin/sh\necho fired > "%s"\n' % (tmp_path / "FIRED"))
    return path


def wait_for(path, seconds=15):
    end = time.time() + seconds
    while time.time() < end:
        if Path(path).exists():
            return True
        time.sleep(0.2)
    return False


def stop(tmp_path):
    pid = tmp_path / "state" / "deadman.pid"
    if pid.exists():
        subprocess.run(["bash", "-c", '. "$LIB"; deadman_stop "$1"', "x", str(pid)],
                       env=dict(os.environ, LIB=str(LIB)))


def test_the_timer_fires_at_its_deadline_file_and_the_deadline_moves_by_writing_it(tmp_path):
    env = env_of(tmp_path)
    kill = kill_script(tmp_path)
    (tmp_path / "state").mkdir()
    try:
        bash('deadman_arm box-1 testprovider "$S" "%s" $(( $(date +%%s) + 3600 )) "its own unit" "true %%MIN%%"' % kill,
             env)
        state = tmp_path / "state"
        pid = int((state / "deadman.pid").read_text())
        os.kill(pid, 0)                                            # the timer runs, in its own session
        assert os.getsid(pid) != os.getsid(0)
        entry = (tmp_path / "list" / "box-1.env").read_text()
        assert "BOX='box-1'" in entry and "PROVIDER='testprovider'" in entry and "EXTEND_CMD='true %MIN%'" in entry
        time.sleep(2.5)
        assert not (tmp_path / "FIRED").exists()                   # an hour away: nothing fires
        # the deadline moved to now by one write: no restart, the same process fires
        bash('deadman_set "$S" $(date +%s)', env)
        assert wait_for(tmp_path / "FIRED")
        assert "dead-man firing" in (state / "deadman" / "timer.log").read_text()
        # arming again replaces the timer: one per box
        bash('deadman_arm box-1 testprovider "$S" "%s" $(( $(date +%%s) + 3600 ))' % kill, env)
        assert int((state / "deadman.pid").read_text()) != pid
        # cleared after the rental is verified gone: the timer stopped, the box out of the list
        again = int((state / "deadman.pid").read_text())
        bash('deadman_clear box-1 "$S"', env)
        assert not (tmp_path / "list" / "box-1.env").exists() and not (state / "deadman.pid").exists()
        time.sleep(0.5)
        try:
            os.kill(again, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        assert not alive
    finally:
        stop(tmp_path)


def test_a_missing_deadline_fires_and_a_removed_state_ends_the_timer_without_firing(tmp_path):
    env = env_of(tmp_path)
    kill = kill_script(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    try:
        bash('deadman_arm box-2 testprovider "$S" "%s" $(( $(date +%%s) + 3600 ))' % kill, env)
        (state / "mac_deadline").unlink()                           # unreadable deadline: fail safe, it fires
        assert wait_for(tmp_path / "FIRED")
        (tmp_path / "FIRED").unlink()
        bash('deadman_arm box-2 testprovider "$S" "%s" $(( $(date +%%s) + 3600 ))' % kill, env)
        pid = int((state / "deadman.pid").read_text())
        state.rename(tmp_path / "state.down")                       # the tool's own teardown moved the state away
        for _ in range(40):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.2)
        else:
            raise AssertionError("the timer outlived its state directory")
        assert not (tmp_path / "FIRED").exists()
        # a deadline that is not a number is refused, and a box name with a path in it is not registered
        assert bash('deadman_set "%s" soon' % (tmp_path / "state.down"), env, check=False).returncode != 0
        assert bash('deadman_register ../x p "$S"', env, check=False).returncode != 0
    finally:
        subprocess.run(["bash", "-c", '. "$LIB"; deadman_stop "$1"', "x", str(tmp_path / "state.down" / "deadman.pid")],
                       env=dict(os.environ, LIB=str(LIB)))


def test_status_extend_off_and_on_go_through_the_owning_tools_extend(tmp_path):
    env = env_of(tmp_path)
    kill = kill_script(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    # the owning tool's extend, here a script that moves the Mac deadline as every tool's extend does first
    extend = tmp_path / "extend.sh"
    extend.write_text('#!/bin/bash\n. "$LIB"\necho "$1" >> "%s"\ndeadman_set "%s" $(( $(date +%%s) + $1 * 60 ))\n' % (
        tmp_path / "extends", state))
    cli = lambda *a: subprocess.run(["bash", str(CLI), *a], env=env, capture_output=True, text=True, timeout=60)  # noqa: E731
    try:
        assert "no rented box is listed" in cli("status").stdout
        bash('deadman_arm box-3 testprovider "$S" "%s" $(( $(date +%%s) + 600 )) "its own unit deletes it" '
             '"bash %s %%MIN%%"' % (kill, extend), env)
        # a second box whose deadline is fixed at launch, and one whose lease is its queue
        fixed = tmp_path / "fixed"
        fixed.mkdir()
        env2 = dict(env, S=str(fixed))
        bash('deadman_arm leg-1 testprovider "$S" "%s" $(( $(date +%%s) + 600 )) "a timer on the droplet" ""' % kill, env2)
        got = cli("status")
        assert got.returncode == 0, got.stdout + got.stderr
        line = [ln for ln in got.stdout.splitlines() if ln.startswith("box-3 ")][0]
        assert "testprovider" in line and "Mac timer running" in line and "on the box: its own unit deletes it" in line
        assert "(in 9 min)" in line or "(in 10 min)" in line
        # extend: through the tool's command, with the minutes
        got = cli("extend", "box-3", "45")
        assert got.returncode == 0, got.stdout + got.stderr
        assert (tmp_path / "extends").read_text().split() == ["45"]
        left = int((state / "mac_deadline").read_text()) - time.time()
        assert 44 * 60 < left <= 45 * 60
        # off: a hold with an end (a day), shown; on: armed again
        got = cli("off", "box-3")
        assert got.returncode == 0 and "HELD" in got.stdout, got.stdout + got.stderr
        assert (tmp_path / "extends").read_text().split() == ["45", "1440"]
        assert "HELD OFF until" in cli("status").stdout
        got = cli("on", "box-3", "30")
        assert got.returncode == 0 and "armed again" in got.stdout
        assert "HELD" not in cli("status").stdout and (tmp_path / "extends").read_text().split()[-1] == "30"
        # a box with no command that moves it says so; a name that is not listed is refused; minutes are a number
        got = cli("extend", "leg-1", "30")
        assert got.returncode == 1 and "fixed at launch" in got.stderr
        assert cli("extend", "nobody", "30").returncode == 1 and cli("extend", "box-3", "soon").returncode == 1
        assert cli("off", "../x").returncode == 1
        # a box whose Mac timer died is said loudly and status exits 1
        bash('deadman_stop "$S/deadman.pid"', env)
        got = cli("status")
        assert got.returncode == 1 and "MAC TIMER NOT RUNNING" in got.stdout
        # a box whose state is gone ended: it leaves the list
        bash('deadman_stop "$S/deadman.pid"', env2)
        fixed.rename(tmp_path / "fixed.down")
        assert "leg-1  ENDED" in cli("status").stdout and not (tmp_path / "list" / "leg-1.env").exists()
    finally:
        stop(tmp_path)


def test_the_on_box_unit_deletes_at_its_deadline_file_and_fails_safe(tmp_path):
    env = env_of(tmp_path)
    url = "https://api.example.invalid/v2/things/42/?force=true&x=1"
    got = bash('deadman_box_unit /root/.guard "%s" 900 "thing 42"; echo "---"; deadman_box_set /root/.guard 1700000000'
               % url, env)
    unit, command = got.stdout.split("---\n")
    assert "-X DELETE '%s'" % url in unit and "--max-time 900" in unit and "curl -K /root/.guard/curlrc" in unit
    assert "ExecStart=/bin/sh /root/.guard/selfkill.sh" in unit and "Restart=always" in unit
    assert "box_persist_run.sh --flush-all 120" in unit and "@" not in unit.replace("%{http_code}", "")
    # a missing or unreadable deadline counts as passed
    assert "d=$(cat /root/.guard/deadline 2>/dev/null); case \"$d\" in ''|*[!0-9]*) d=0 ;; esac" in unit
    assert unit.rstrip().endswith("sleep 2")
    script = tmp_path / "install.sh"
    script.write_text(unit)
    assert subprocess.run(["sh", "-n", str(script)]).returncode == 0
    selfkill = unit.split("<<'SK'\n", 1)[1].split("\nSK\n", 1)[0]
    (tmp_path / "selfkill.sh").write_text(selfkill + "\n")
    assert subprocess.run(["sh", "-n", str(tmp_path / "selfkill.sh")]).returncode == 0
    assert command.strip() == ("printf '%s\\n' 1700000000 > /root/.guard/deadline.tmp && mv /root/.guard/deadline.tmp "
                               "/root/.guard/deadline && cat /root/.guard/deadline && systemctl is-active "
                               "mojolearn-selfkill.service")


def test_every_rent_tool_uses_the_one_dead_man_and_keeps_no_copy_of_its_own():
    for name in RENT_TOOLS:
        text = (ROOT / "tools" / name).read_text()
        # no tool starts a timer its own way, and none keeps its own deadline loop or on-box unit
        assert "exec sh \"$0\"' \"$" not in text, name
        assert "deadman_session.py" not in text, name
        assert "cat > /etc/systemd/system/mojolearn-selfkill.service" not in text, name
        assert "mac_deadline' 2>/dev/null); case" not in text and 'mac_deadline" 2>/dev/null); case' not in text, name
    for name, call in (("dev_pod.sh", "deadman_arm \"$KEY\" runpod"), ("do_amd_steward.sh", "deadman_arm \"$NAME\" digitalocean"),
                       ("hotaisle_vm_lib.sh", "deadman_arm \"$(basename \"$1\")\" hotaisle"),
                       ("do_extra_leg.sh", "deadman_arm \"$NAME\" digitalocean"),
                       ("runpod_cpu_leg.sh", "deadman_arm \"$POD_NAME\" runpod"),
                       ("nvidia_central.sh", "deadman_register \"$k\" runpod")):
        assert call in (ROOT / "tools" / name).read_text(), name
    for name in ("do_amd_steward.sh", "hotaisle_vm_lib.sh"):
        assert "deadman_box_unit " in (ROOT / "tools" / name).read_text(), name
    # every tool arms before its create call
    steward = (ROOT / "tools" / "do_amd_steward.sh").read_text()
    assert steward.index("    arm_mac_deadman\n") < steward.index("do_call POST droplets")
    leg = (ROOT / "tools" / "runpod_cpu_leg.sh").read_text()
    assert leg.index('deadman_arm "$POD_NAME"') < leg.index('rp_call POST "$RP/pods"')
    assert os.access(CLI, os.X_OK)
