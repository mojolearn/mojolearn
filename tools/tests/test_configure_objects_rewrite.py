"""Tool tests for tools/ops/once/configure_objects_rewrite.py (lane w650, 2026-12-23; PYTORCH_ALIGNMENT task S6):
the one-time rewrite of Sequential.configure's old string form into the loss, optimizer and schedule objects. Planted
inputs, expected outputs written by hand; no library, no build, no network (temp files only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops" / "once"))

import configure_objects_rewrite as rw  # noqa: E402

LANE = "src/core/schema/verify_lanes.d/X.json"
CASE = "src/capi/tests/member_cases_x.json"


def _call(*values):
    return {"method": "configure", "values": list(values)}


def _s(key, text):
    return {"key": key, "kind": "str", "text": text}


def _f(key, x):
    return {"key": key, "kind": "float", "number": x}


def _i(key, x):
    return {"key": key, "kind": "int", "integer": x}


def _rewrite(call, path=LANE, torch_constant=False):
    names = {"n": 0}
    return rw.rewrite_call(call, rw.Encoder("/capi/tests/" in path), names, "t", torch_constant)


def test_sgd_mse_verify_form():
    out = _rewrite(_call(_s("loss", "mse"), _s("optimizer", "sgd"), _f("lr", 0.125)))
    assert out == [
        {"make": "MSELoss", "as": "$cfg_loss_1"},
        {"make": "SGD", "values": [_f("lr", 0.125)], "as": "$cfg_opt_1"},
        {"method": "configure", "values": [{"key": "loss", "ref": "$cfg_loss_1"},
                                           {"key": "optimizer", "ref": "$cfg_opt_1"}]}]


def test_member_case_form_and_on_kept():
    call = {"method": "configure", "on": "$c", "values": [_s("loss", "mse"), _s("optimizer", "adam"), _f("lr", 0.01)]}
    out = _rewrite(call, CASE)
    assert out[0] == {"make": {"estimator": "MSELoss", "construct": []}, "as": "$cfg_loss_1"}
    assert out[1] == {"make": {"estimator": "Adam", "construct": [{"param": "lr", "kind": "float", "value": 0.01}]},
                      "as": "$cfg_opt_1"}
    assert out[2] == {"method": "configure", "on": "$c", "values": [{"key": "loss", "ref": "$cfg_loss_1"},
                                                                   {"key": "optimizer", "ref": "$cfg_opt_1"}]}


def test_defaults_that_differ_are_written():
    # the old default optimizer is adam at lr 0.001; AdamW's class weight_decay 0.01 is written as the old 0.0
    out = _rewrite(_call(_s("loss", "mse"), _s("optimizer", "adamw")))
    assert out[1] == {"make": "AdamW", "values": [_f("lr", 0.001), _f("weight_decay", 0.0)], "as": "$cfg_opt_1"}
    out = _rewrite(_call(_s("loss", "mse")))
    assert out[1] == {"make": "Adam", "values": [_f("lr", 0.001)], "as": "$cfg_opt_1"}


def test_momentum_and_betas():
    out = _rewrite(_call(_s("loss", "mse"), _s("optimizer", "momentum"), _f("lr", 0.1)))
    assert out[1]["values"] == [_f("lr", 0.1), _f("momentum", 0.9)]
    out = _rewrite(_call(_s("loss", "mse"), _s("optimizer", "adam"), _f("beta2", 0.99)))
    assert out[1]["values"] == [_f("lr", 0.001), {"key": "betas", "kind": "numbers", "tuple": [0.9, 0.99]}]


def test_loss_options_and_schedule():
    out = _rewrite(_call(_s("loss", "huber"), _f("huber_delta", 0.5), _s("reduction", "sum"), _s("optimizer", "sgd"),
                         _f("lr", 0.25), _s("schedule", "step"), _i("step_size", 2)))
    assert out[0] == {"make": "HuberLoss", "values": [_s("reduction", "sum"), _f("delta", 0.5)], "as": "$cfg_loss_1"}
    # audit w673: the schedule is made over the optimizer made beside it (lane w662: StepLR has no base_lr; the rate
    # is the optimizer's lr), its gamma None read as the class default 0.1 and not written
    assert out[1] == {"make": "SGD", "values": [_f("lr", 0.25)], "as": "$cfg_opt_1"}
    assert out[2] == {"make": "StepLR", "values": [{"key": "optimizer", "ref": "$cfg_opt_1"}, _i("step_size", 2)],
                      "as": "$cfg_sched_1"}
    assert out[3]["values"][2] == {"key": "scheduler", "ref": "$cfg_sched_1"}
    # StepLR's step_size is required: the old default 1 is written
    out = _rewrite(_call(_s("loss", "mse"), _s("optimizer", "sgd"), _s("schedule", "step")))
    assert out[2]["values"] == [{"key": "optimizer", "ref": "$cfg_opt_1"}, _i("step_size", 1)]


def test_member_case_schedule_takes_its_optimizer():
    # audit w673: the member-case grammar's made-state argument is {"param", "ref"} (conformance_cases.py _construct);
    # OneCycleLR's max_lr is the old lr, cycle_momentum False is the old form's only served value
    call = _call(_s("loss", "mse"), _s("optimizer", "adam"), _f("lr", 0.5), _s("schedule", "one_cycle"),
                 _i("total_steps", 8), {"key": "cycle_momentum", "kind": "bool", "integer": 0})
    out = _rewrite(call, CASE)
    assert out[2] == {"make": {"estimator": "OneCycleLR", "construct": [
        {"param": "optimizer", "ref": "$cfg_opt_1"}, {"param": "max_lr", "kind": "float", "value": 0.5},
        {"param": "total_steps", "kind": "int", "value": 8}, {"param": "cycle_momentum", "kind": "bool", "value": False}]},
        "as": "$cfg_sched_1"}


def test_cross_entropy_options():
    # the per-class weight and ignore_index travel to the loss object; ignore_index None was torch's -100 (not written)
    out = _rewrite(_call(_s("loss", "cross_entropy"), {"key": "weight", "kind": "numbers", "tuple": [1.0, 2.0]},
                         _i("ignore_index", 0), _s("optimizer", "sgd")))
    assert out[0] == {"make": "CrossEntropyLoss", "values": [_i("ignore_index", 0),
                                                             {"key": "weight", "kind": "numbers", "tuple": [1.0, 2.0]}],
                      "as": "$cfg_loss_1"}
    out = _rewrite(_call(_s("loss", "token_cross_entropy"), {"key": "ignore_index", "kind": "None"}))
    assert out[0] == {"make": "TokenCrossEntropyLoss", "as": "$cfg_loss_1"}


def test_configure_keywords_and_scaler():
    out = _rewrite(_call(_s("loss", "mse"), _s("optimizer", "sgd"), _f("lr", 0.1), _i("accumulation_steps", 3),
                         _f("max_grad_norm", 1.0), {"key": "grad_scaler", "kind": "bool", "integer": 1},
                         _f("init_scale", 8.0)))
    assert out[2] == {"make": "GradScaler", "values": [_f("init_scale", 8.0)], "as": "$cfg_scaler_1"}
    assert out[3]["values"] == [{"key": "loss", "ref": "$cfg_loss_1"}, {"key": "optimizer", "ref": "$cfg_opt_1"},
                                _f("max_grad_norm", 1.0), _i("accumulation_steps", 3),
                                {"key": "grad_scaler", "ref": "$cfg_scaler_1"}]


def test_lamb_clips_with_its_own_norm():
    out = _rewrite(_call(_s("loss", "mse"), _s("optimizer", "lamb"), {"key": "max_grad_norm", "kind": "None"}))
    assert out[1]["values"] == [_f("lr", 0.001), {"key": "max_grad_norm", "kind": "None"}]
    assert len(out[2]["values"]) == 2  # nothing of max_grad_norm on configure


def test_refused_forms_fail():
    for call in (_call(_s("loss", "mse"), _i("ignore_index", 0)),                      # another loss's option
                 _call(_s("loss", "mse"), _s("reduction", "batchmean")),               # batchmean is KLDivLoss's
                 _call(_s("loss", "mse"), _s("optimizer", "sgd"), _f("momentum", 0.5)),  # sgd ignores momentum
                 _call(_s("loss", "bogus")),
                 _call(_s("loss", "mse"), _s("schedule", "one_cycle"), _i("total_steps", 4)),  # cycle_momentum True
                 _call(_s("loss", "mse"), _s("schedule", "constant_factor"))):          # task O's ConstantLR
        try:
            _rewrite(call)
        except rw.RewriteError:
            continue
        raise AssertionError("not refused: %r" % call)
    # audit w673: a call that expects a refusal, a value read from an earlier call, momentum 0 with Nesterov
    for call in (dict(_call(_s("loss", "mse"), _s("optimizer", "adam")), refusal={"text": "ValueError: x"}),
                 _call(_s("loss", "mse"), {"key": "lr", "kind": "float", "from": "$k.lr"}),
                 _call(_s("loss", "mse"), _s("optimizer", "momentum"), _f("momentum", 0.0),
                       {"key": "nesterov", "kind": "bool", "integer": 1})):
        try:
            _rewrite(call)
        except rw.RewriteError:
            continue
        raise AssertionError("not refused: %r" % call)
    try:
        _rewrite(dict(_call(_s("loss", "mse")), refusal={"any": True}))
    except rw.RewriteError as error:
        assert "expects a refusal" in str(error)


def test_indented_file_keeps_its_form():
    # audit w673: member_cases_conv_c.json is json.dump's indented form (one space a level); a call written so is
    # rewritten so, at the call's own indent
    text = ('{"cases": [\n {\n  "name": "c",\n  "calls": [\n   {\n    "method": "configure",\n    "values": [\n'
            '     {\n      "key": "loss",\n      "kind": "str",\n      "text": "mse"\n     }\n    ]\n   }\n  ]\n }\n]}\n')
    new, count, failures = rw.rewrite_text(text, Path(CASE))
    assert (count, failures) == (1, [])
    assert ('\n   {\n    "make": {\n     "estimator": "MSELoss",\n     "construct": []\n    },\n'
            '    "as": "$cfg_loss_1"\n   },\n   {\n    "make": {\n     "estimator": "Adam",\n') in new
    assert '\n   {\n    "method": "configure",\n    "values": [\n     {\n      "key": "loss",\n' in new
    json.loads(new)
    assert rw.rewrite_text(new, Path(CASE)) == (new, 0, [])


def test_text_rewrite_keeps_the_file_and_is_idempotent(tmp_path):
    text = ('{"lanes": [\n'
            '  {"lane": "a", "calls": [{"method": "linear", "values": [{"key": "out_features", "kind": "int", '
            '"integer": 1}]},\n'
            '               {"method": "configure", "values": [{"key": "loss", "kind": "str", "text": "mse"}, '
            '{"key": "optimizer", "kind": "str", "text": "sgd"}]}]}\n'
            ']}\n')
    new, count, failures = rw.rewrite_text(text, Path(LANE))
    assert (count, failures) == (1, [])
    assert new.startswith('{"lanes": [\n  {"lane": "a", "calls": [{"method": "linear"')
    assert ('\n               {"make": "MSELoss", "as": "$cfg_loss_1"},\n               {"make": "SGD", "values": '
            '[{"key": "lr", "kind": "float", "number": 0.001}], "as": "$cfg_opt_1"},\n'
            '               {"method": "configure", "values": [{"key": "loss", "ref": "$cfg_loss_1"}, '
            '{"key": "optimizer", "ref": "$cfg_opt_1"}]}]}\n]}\n') in new
    json.loads(new)
    again, count2, failures2 = rw.rewrite_text(new, Path(LANE))
    assert (again, count2, failures2) == (new, 0, [])


def test_main_check_and_write(tmp_path, capsys):
    src = tmp_path / "src"
    (src / "core" / "schema" / "verify_lanes.d").mkdir(parents=True)
    (src / "capi" / "tests").mkdir(parents=True)
    lane = src / "core" / "schema" / "verify_lanes.d" / "G.json"
    lane.write_text('{"lanes": [{"lane": "a", "calls": [{"method": "configure", "values": [{"key": "loss", "kind": '
                    '"str", "text": "l1"}, {"key": "optimizer", "kind": "str", "text": "sgd"}]}]}]}\n')
    (src / "core" / "schema" / "verify_lanes.json").write_text('{"lanes": []}\n')
    case = src / "capi" / "tests" / "member_cases_x.json"
    case.write_text('{"cases": [{"name": "c", "calls": [{"method": "configure", "values": [{"key": "loss", "kind": '
                    '"str", "text": "mse"}, {"key": "optimizer", "kind": "str", "text": "nonesuch"}]}]}]}\n')
    before = lane.read_text()
    # audit w673: the dry run's summary per file (found, rewritten, failed) and its failures; nothing written
    assert rw.main(["--dry-run", "--root", str(src)]) == 2
    out = capsys.readouterr().out
    assert "found  rewritten  failed  file\n" in out
    assert "    1          1       0  %s\n" % lane in out
    assert "    1          0       1  %s\n" % case in out
    assert "    2          1       1  total\n" in out
    assert "optimizer 'nonesuch' has no optimizer class" in out
    assert lane.read_text() == before
    assert rw.main(["--check", "--root", str(src)]) == 2  # the case fails: nothing written
    assert lane.read_text() == before
    case.write_text(case.read_text().replace("nonesuch", "adagrad"))
    assert rw.main(["--check", "--root", str(src)]) == 1
    assert lane.read_text() == before
    out = capsys.readouterr().out
    assert "    2  configure calls in the old form" in out
    assert rw.main(["--root", str(src)]) == 0
    assert '"make": "L1Loss"' in lane.read_text()
    assert '"make": {"estimator": "Adagrad", "construct": [{"param": "lr", "kind": "float", "value": 0.001}]}' in (
        case.read_text())
    assert rw.main(["--check", "--root", str(src)]) == 0
