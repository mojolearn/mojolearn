# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_layering.py: each rule fails on a small tree and passes on its clean form; an allowed leaf of a
stack may be linked directly; the data's own problems are reported (lane split-build round 3, sub-lane
split-layering). The `words` rule: an internal word in an Error( text or a schema refusal text is found, a comment, a
docstring, a build message, a check program and a verify file's lane word are not, and the checkout holds none."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import check_layering as lay  # noqa: E402


def mod(root, rel, *imports):
    """A Mojo module at `rel` (import-root-relative: written under src/) importing the dotted modules `imports`."""
    path = root / "src" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join("from %s import thing\n" % dotted for dotted in imports) + "\n\ndef body():\n    pass\n")


def write_data(root, family_in_core=(), leaves=None, all_leaves=False, extra_units=()):
    """Two families (fa: unit alpha, dir fa; fb: unit beta, dir fb), one stack (stk, unit stk, one leaf), the floor
    core/ and capi/, the C root capi/root.mojo and one front overlay core/resolve.mojo."""
    units = {
        "front": {"root": "capi/root.mojo",
                  "overlay": {"core/resolve.mojo": "capi/split/front/core/resolve.mojo"}, "function_rows": []},
        "units": [
            {"unit": "alpha", "root": "capi/split/unit_alpha.mojo", "member_rows": ["fa/rows_alpha.mojo"],
             "function_rows": [], "families": [1], "kind_families": [], "words_families": []},
            {"unit": "beta", "root": "capi/split/unit_beta.mojo", "member_rows": ["fb/rows_beta.mojo"],
             "function_rows": [], "families": [2], "kind_families": [], "words_families": []},
            {"unit": "stk", "root": "capi/split/unit_stk.mojo", "member_rows": [], "function_rows": [],
             "families": [], "kind_families": [], "words_families": []},
        ] + list(extra_units),
    }
    data = {
        "schema": "mojolearn.layering.v1",
        "floor_dirs": ["core", "capi"],
        "base_dirs": [],
        "split_generated": [],
        "stacks": [{"dir": "stk", "unit": "stk", "all_leaves": all_leaves,
                    "leaves": [{"module": "stk/leaf.mojo", "reason": "a hot inner kernel"}] if leaves is None
                    else leaves}],
        "families": [{"family": "fa", "units": ["alpha"], "dirs": ["fa"]},
                     {"family": "fb", "units": ["beta"], "dirs": ["fb"]}],
        "family_in_core": list(family_in_core),
    }
    (root / "tools" / "ops").mkdir(parents=True, exist_ok=True)
    (root / "tools" / "ops" / "capi_units.json").write_text(json.dumps(units, indent=1) + "\n")
    (root / "tools" / "ops" / "layering.json").write_text(json.dumps(data, indent=1) + "\n")


def clean_tree(root):
    """A tree with no violation: the C root reaches the families only through the resolver's single form (whose
    split form imports only the floor); fa links the stack's leaf; the unit roots import their own rows."""
    mod(root, "capi/root.mojo", "core.entry")
    mod(root, "core/entry.mojo", "core.resolve", "core.words")
    mod(root, "core/words.mojo")
    mod(root, "core/resolve.mojo", "fa.rows_alpha", "fb.rows_beta")
    mod(root, "capi/split/front/core/resolve.mojo", "core.words")
    mod(root, "capi/split/unit_alpha.mojo", "fa.rows_alpha", "core.words")
    mod(root, "capi/split/unit_beta.mojo", "fb.rows_beta")
    mod(root, "fa/rows_alpha.mojo", "fa.model", "core.words")
    mod(root, "fa/model.mojo", "stk.leaf", "core.words")
    mod(root, "fb/rows_beta.mojo", "fb.model")
    mod(root, "fb/model.mojo", "core.words")
    mod(root, "capi/split/unit_stk.mojo", "stk.inner")
    mod(root, "stk/leaf.mojo", "core.words")
    mod(root, "stk/inner.mojo", "stk.leaf")
    write_data(root)


def lines(root, **kw):
    violations, modules = lay.check(root, **kw)
    assert modules > 0
    return [lay.line_of(v) for v in violations]


def test_a_clean_tree_passes(tmp_path):
    clean_tree(tmp_path)
    found, _modules = lay.check(tmp_path)
    assert found == [], found


def test_clean_tree_reaches_every_module(tmp_path):
    clean_tree(tmp_path)
    lay_ = lay.load(tmp_path)
    edges = lay.walk(lay_.root, lay_.starts(), 1)
    assert "stk/inner.mojo" in edges and "capi/split/front/core/resolve.mojo" in edges, sorted(edges)


def test_a_floor_importing_a_family_fails(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "core/words.mojo", "fa.model")
    assert "LAYERING a core/words.mojo -> fa/model.mojo" in lines(tmp_path)


def test_a_floor_importing_a_stack_fails(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "core/entry.mojo", "core.resolve", "core.words", "stk.leaf")
    assert lines(tmp_path) == ["LAYERING a core/entry.mojo -> stk/leaf.mojo"]


def test_a_single_form_with_a_split_form_is_not_judged(tmp_path):
    # core/resolve.mojo imports both families: it is the overlay's single form, so only its split form is judged
    clean_tree(tmp_path)
    assert not any("core/resolve.mojo ->" in x and not x.startswith("LAYERING d") for x in lines(tmp_path))


def test_a_split_generated_module_is_not_judged(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "core/hooks.mojo", "fb.model")
    mod(tmp_path, "core/entry.mojo", "core.resolve", "core.words", "core.hooks")
    assert "LAYERING a core/hooks.mojo -> fb/model.mojo" in lines(tmp_path)
    data = json.loads((tmp_path / "tools/ops/layering.json").read_text())
    data["split_generated"] = [{"module": "core/hooks.mojo", "reason": "the stage writes its split form"}]
    (tmp_path / "tools/ops/layering.json").write_text(json.dumps(data))
    assert lines(tmp_path) == []


def test_b_a_family_importing_another_family_fails(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "fa/model.mojo", "stk.leaf", "fb.model")
    assert lines(tmp_path) == ["LAYERING b fa/model.mojo -> fb/model.mojo"]


def test_b_a_stack_non_leaf_fails_and_its_leaf_passes(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "fa/model.mojo", "stk.leaf", "stk.inner")
    assert lines(tmp_path) == ["LAYERING b fa/model.mojo -> stk/inner.mojo"]
    # the same edge passes once stk/inner.mojo is an allowed leaf
    write_data(tmp_path, leaves=[{"module": "stk/leaf.mojo", "reason": "r"}, {"module": "stk/inner.mojo", "reason": "r"}])
    assert lines(tmp_path) == []


def test_b_without_the_leaf_row_the_same_edge_fails(tmp_path):
    clean_tree(tmp_path)
    write_data(tmp_path, leaves=[])
    assert lines(tmp_path) == ["LAYERING b fa/model.mojo -> stk/leaf.mojo"]


def test_a_stack_whose_every_module_is_a_leaf(tmp_path):
    clean_tree(tmp_path)
    write_data(tmp_path, leaves=[], all_leaves=True)
    assert lines(tmp_path) == []


def test_a_stack_importing_a_family_fails(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "stk/inner.mojo", "stk.leaf", "fa.model")
    assert "LAYERING b stk/inner.mojo -> fa/model.mojo" in lines(tmp_path)


def test_a_unit_root_importing_another_family_fails(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "capi/split/unit_alpha.mojo", "fa.rows_alpha", "fb.model")
    assert lines(tmp_path) == ["LAYERING b capi/split/unit_alpha.mojo -> fb/model.mojo"]


def test_a_stack_of_several_dirs_is_one_group(tmp_path):
    # "dirs" puts stk2/ in the stk stack: stk/ and stk2/ import each other freely, a family importing a non-leaf of
    # stk2/ is (b) against the stack, a leaf row of stk2/ is a leaf of stk, and stk2/ is no longer unmapped
    clean_tree(tmp_path)
    mod(tmp_path, "stk/inner.mojo", "stk.leaf", "stk2.deep")
    mod(tmp_path, "stk2/deep.mojo", "stk.leaf")
    mod(tmp_path, "stk2/words.mojo", "core.words")
    mod(tmp_path, "fa/model.mojo", "stk.leaf", "stk2.deep", "stk2.words")
    found = lines(tmp_path)
    assert any(x.startswith("LAYERING map stk2/ -> (no family, stack, floor or base directory") for x in found), found
    data = json.loads((tmp_path / "tools/ops/layering.json").read_text())
    data["stacks"][0]["dirs"] = ["stk", "stk2"]
    data["stacks"][0]["leaves"].append({"module": "stk2/words.mojo", "reason": "words"})
    (tmp_path / "tools/ops/layering.json").write_text(json.dumps(data))
    assert lines(tmp_path) == ["LAYERING b fa/model.mojo -> stk2/deep.mojo"]
    layering = lay.load(tmp_path)
    assert layering.place("stk2/deep.mojo") == ("group", frozenset(["stk"]))
    assert layering.is_leaf("stk2/words.mojo")
    # a directory claimed by a stack's dirs and by a family is a map problem
    data["families"][1]["dirs"] = ["fb", "stk2"]
    (tmp_path / "tools/ops/layering.json").write_text(json.dumps(data))
    assert "LAYERING map stk2/ -> (in stk and fb)" in lines(tmp_path)


def test_root_serves_lets_only_the_stack_unit_root_import_its_tables(tmp_path):
    # lane untangle3 (untangle-nn-AUDIT H1): the stk unit root answers an entry with fb's table; without the row it is
    # rule b, with "root_serves" it passes; another stk module importing the table is rule b AND a map problem; a
    # root_serves row naming a module of the stack itself, or no file, is a map problem
    clean_tree(tmp_path)
    mod(tmp_path, "fb/table.mojo", "core.words")
    mod(tmp_path, "capi/split/unit_stk.mojo", "stk.inner", "fb.table")
    assert lines(tmp_path) == ["LAYERING b capi/split/unit_stk.mojo -> fb/table.mojo"]
    data = json.loads((tmp_path / "tools/ops/layering.json").read_text())
    data["stacks"][0]["root_serves"] = {"reason": "the stack unit answers its entry with fb's table",
                                         "modules": ["fb/table.mojo"]}
    (tmp_path / "tools/ops/layering.json").write_text(json.dumps(data))
    assert lines(tmp_path) == []
    mod(tmp_path, "stk/inner.mojo", "stk.leaf", "fb.table")
    found = lines(tmp_path)
    assert "LAYERING b stk/inner.mojo -> fb/table.mojo" in found, found
    assert any(x.startswith("LAYERING map fb/table.mojo -> (root_serves module of capi/split/unit_stk.mojo imported"
                            " outside its root") for x in found), found
    mod(tmp_path, "stk/inner.mojo", "stk.leaf")
    data["stacks"][0]["root_serves"]["modules"] = ["fb/table.mojo", "stk/inner.mojo", "fb/none.mojo"]
    (tmp_path / "tools/ops/layering.json").write_text(json.dumps(data))
    found = lines(tmp_path)
    assert "LAYERING map stk/inner.mojo -> (root_serves of stk: not another group's module)" in found, found
    assert "LAYERING map fb/none.mojo -> (root_serves of stk: no such file)" in found, found


def test_root_serves_of_a_family_row_is_per_unit(tmp_path):
    # a family row names, per unit, the other groups' modules its unit root imports (the language units' rows in
    # neural directories); a unit that is not the row's own is a map problem
    clean_tree(tmp_path)
    mod(tmp_path, "fb/table.mojo", "core.words")
    mod(tmp_path, "capi/split/unit_alpha.mojo", "fa.rows_alpha", "core.words", "fb.table")
    assert lines(tmp_path) == ["LAYERING b capi/split/unit_alpha.mojo -> fb/table.mojo"]
    data = json.loads((tmp_path / "tools/ops/layering.json").read_text())
    data["families"][0]["root_serves"] = {"reason": "the alpha unit's rows sit in fb/", "units": {"alpha": ["fb/table.mojo"]}}
    (tmp_path / "tools/ops/layering.json").write_text(json.dumps(data))
    assert lines(tmp_path) == []
    data["families"][0]["root_serves"]["units"] = {"beta": ["fb/table.mojo"]}
    (tmp_path / "tools/ops/layering.json").write_text(json.dumps(data))
    found = lines(tmp_path)
    assert "LAYERING map group:fa -> (root_serves names 'beta', not a unit of this group with a root)" in found, found
    assert "LAYERING b capi/split/unit_alpha.mojo -> fb/table.mojo" in found, found


def test_root_serves_refuses_another_images_code_and_derives_own_rows(tmp_path):
    # audit untangle3: a listed module that another unit root also compiles (its split-view closure reaches it) is a
    # map problem and its edge stays rule b; a unit's own rows file sitting in another group's directory is derived
    # from capi_units.json (no listing); listing it, or another unit's rows, is a map problem
    clean_tree(tmp_path)
    mod(tmp_path, "fb/table.mojo", "core.words")
    mod(tmp_path, "capi/split/unit_stk.mojo", "stk.inner", "fb.table")
    mod(tmp_path, "fb/model.mojo", "core.words", "fb.table")  # beta's rows reach the table: beta compiles it too
    data = json.loads((tmp_path / "tools/ops/layering.json").read_text())
    data["stacks"][0]["root_serves"] = {"reason": "test", "modules": ["fb/table.mojo"]}
    (tmp_path / "tools/ops/layering.json").write_text(json.dumps(data))
    found = lines(tmp_path)
    assert "LAYERING b capi/split/unit_stk.mojo -> fb/table.mojo" in found, found
    assert any(x.startswith("LAYERING map fb/table.mojo -> (root_serves of stk for unit stk: also compiled by "
                            "capi/split/unit_beta.mojo") for x in found), found
    # a single form replaced by its split form in every image does not count: beta reaches the table only through it
    mod(tmp_path, "fb/model.mojo", "core.words", "core.resolve")
    mod(tmp_path, "core/resolve.mojo", "fa.rows_alpha", "fb.rows_beta", "fb.table")
    assert lines(tmp_path) == []
    # derived: alpha's rows file in fb/ (capi_units.json) needs no listing; listing it, or beta's rows, is refused
    mod(tmp_path, "fb/rows_alpha2.mojo", "core.words")
    mod(tmp_path, "capi/split/unit_alpha.mojo", "fa.rows_alpha", "core.words", "fb.rows_alpha2")
    units = json.loads((tmp_path / "tools/ops/capi_units.json").read_text())
    units["units"][0]["function_rows"] = ["fb/rows_alpha2.mojo"]
    (tmp_path / "tools/ops/capi_units.json").write_text(json.dumps(units))
    assert lines(tmp_path) == []
    data["families"][0]["root_serves"] = {"reason": "test", "units": {"alpha": ["fb/rows_alpha2.mojo",
                                                                               "fb/rows_beta.mojo"]}}
    (tmp_path / "tools/ops/layering.json").write_text(json.dumps(data))
    found = lines(tmp_path)
    assert any(x.startswith("LAYERING map fb/rows_alpha2.mojo -> (root_serves of fa: unit alpha's own rows")
               for x in found), found
    assert "LAYERING map fb/rows_beta.mojo -> (root_serves of fa for unit alpha: another unit's code (beta))" in found, \
        found


def test_leaf_importing_its_own_stack_non_leaf_fails(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "stk/leaf.mojo", "core.words", "stk.inner")
    mod(tmp_path, "stk/inner.mojo")
    found = lines(tmp_path)
    assert "LAYERING leaf stk/leaf.mojo -> stk/inner.mojo" in found
    assert not any(x.startswith("LAYERING b fa/model.mojo") for x in found), found


def test_c_family_code_in_core_fails_and_its_importers_are_judged(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "core/fa_member.mojo", "fa.model", "core.words")
    mod(tmp_path, "fa/rows_alpha.mojo", "fa.model", "core.words", "core.fa_member")
    mod(tmp_path, "core/entry.mojo", "core.resolve", "core.words", "core.fa_member")
    write_data(tmp_path, family_in_core=[{"module": "core/fa_member.mojo", "family": "fa", "reason": "fa's member"}])
    found = lines(tmp_path)
    assert "LAYERING c core/fa_member.mojo -> fa" in found
    assert "LAYERING a core/entry.mojo -> core/fa_member.mojo" in found
    # family code in core/ imports its own family freely
    assert not any(x.startswith("LAYERING a core/fa_member.mojo") for x in found), found
    assert not any("fa/rows_alpha.mojo -> core/fa_member.mojo" in x for x in found), found


def test_c_rows_of_a_unit_in_core_are_family_code(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "core/rows_gamma.mojo", "fa.model")
    mod(tmp_path, "capi/split/unit_alpha.mojo", "fa.rows_alpha", "core.rows_gamma")
    gamma = {"unit": "alpha", "root": "capi/split/unit_alpha.mojo", "member_rows": ["fa/rows_alpha.mojo",
             "core/rows_gamma.mojo"], "function_rows": [], "families": [1], "kind_families": [], "words_families": []}
    write_data(tmp_path)
    units = json.loads((tmp_path / "tools/ops/capi_units.json").read_text())
    units["units"][0] = gamma
    (tmp_path / "tools/ops/capi_units.json").write_text(json.dumps(units))
    assert lines(tmp_path) == ["LAYERING c core/rows_gamma.mojo -> fa"]


def test_c_passes_once_the_module_moved(tmp_path):
    clean_tree(tmp_path)
    write_data(tmp_path, family_in_core=[{"module": "core/gone.mojo", "family": "fa", "reason": "moved"}])
    # a row whose module is no longer in core/ is stale: the data must drop it
    assert lines(tmp_path) == ["LAYERING map core/gone.mojo -> (family_in_core row: no such file; delete the row)"]


def test_d_a_split_form_importing_a_family_fails(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "capi/split/front/core/resolve.mojo", "core.words", "fb.model")
    assert lines(tmp_path) == ["LAYERING d capi/split/front/core/resolve.mojo -> fb/model.mojo"]


def test_d_a_split_form_importing_family_code_in_core_fails(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "core/fb_member.mojo", "fb.model")
    mod(tmp_path, "capi/split/front/core/resolve.mojo", "core.words", "core.fb_member")
    write_data(tmp_path, family_in_core=[{"module": "core/fb_member.mojo", "family": "fb", "reason": "fb's member"}])
    found = lines(tmp_path)
    assert "LAYERING d capi/split/front/core/resolve.mojo -> core/fb_member.mojo" in found
    assert "LAYERING c core/fb_member.mojo -> fb" in found


def test_a_seam_split_form_found_on_disk_exempts_its_single_form(tmp_path):
    # a seam written by a sub-lane before the owner adds it to the overlay: its split form on disk exempts it
    clean_tree(tmp_path)
    mod(tmp_path, "core/seam_fa.mojo", "fa.model")
    mod(tmp_path, "capi/split/front/core/seam_fa.mojo", "core.words")
    mod(tmp_path, "core/entry.mojo", "core.resolve", "core.words", "core.seam_fa")
    assert lines(tmp_path) == []


def test_map_problems(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "fa/model.mojo", "stk.leaf", "zz.thing")
    mod(tmp_path, "zz/thing.mojo")
    write_data(tmp_path, extra_units=[{"unit": "orphan", "root": "capi/split/unit_orphan.mojo", "member_rows": [],
                                       "function_rows": [], "families": [], "kind_families": [], "words_families": []}])
    found = lines(tmp_path)
    assert "LAYERING map unit:orphan -> (in no family or stack)" in found
    assert any(x.startswith("LAYERING map zz/ -> (no family, stack, floor or base directory") for x in found), found


def test_classes_tsv_joins_the_run_and_is_written(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "core/fb_member.mojo", "fb.model")
    mod(tmp_path, "core/entry.mojo", "core.resolve", "core.words", "core.fb_member")
    tsv = tmp_path / "core_classes.tsv"
    tsv.write_text("module\tclass\ttarget\treason\n"
                   "core/words.mojo\tSHARED\t\tthe floor's words\n"
                   "fb_member\tFAMILY fb\tfb/fb_member.mojo\tfb's member, used by fb only\n"
                   "core/moved.mojo\tFAMILY fa\tfa/moved.mojo\talready moved\n")
    rows = lay.read_classes(tsv)
    assert [r["module"] for r in rows] == ["core/fb_member.mojo", "core/moved.mojo"]
    before = lines(tmp_path)
    assert "LAYERING a core/entry.mojo -> fb/model.mojo" not in before  # core/fb_member is floor: its edge is (a)
    assert "LAYERING a core/fb_member.mojo -> fb/model.mojo" in before
    found, _n = lay.check(tmp_path, classes=rows)
    found = [lay.line_of(v) for v in found]
    assert "LAYERING c core/fb_member.mojo -> fb" in found
    assert "LAYERING a core/entry.mojo -> core/fb_member.mojo" in found
    assert not any(x.startswith("LAYERING a core/fb_member.mojo") for x in found), found
    assert lay.write_classes(tmp_path, tsv) == 1
    data = json.loads((tmp_path / "tools/ops/layering.json").read_text())
    assert data["family_in_core"] == [{"module": "core/fb_member.mojo", "family": "fb",
                                       "reason": "fb's member, used by fb only"}]
    assert data["stacks"][0]["dir"] == "stk"  # the rest of the data is kept
    assert "LAYERING c core/fb_member.mojo -> fb" in lines(tmp_path)


def test_main_exit_codes_and_report(tmp_path, capsys):
    clean_tree(tmp_path)
    assert lay.main(["--root", str(tmp_path), "--workers", "1"]) == 0
    assert "check_layering: 0 violations" in capsys.readouterr().out
    mod(tmp_path, "core/words.mojo", "fa.model")
    assert lay.main(["--root", str(tmp_path), "--workers", "1"]) == 1
    out = capsys.readouterr().out
    assert "LAYERING a core/words.mojo -> fa/model.mojo" in out
    assert "a=1 b=0 c=0 d=0 leaf=0 inner=0 service=0 map=0" in out
    # every edge violation is followed by its chain from a root of the walk (lane w55-layers)
    assert "\n  chain: capi/split/unit_alpha.mojo > core/words.mojo > fa/model.mojo\n" in out
    assert lay.main(["--root", str(tmp_path), "--workers", "1", "--report"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("check_layering report: a=1 b=0") and "floor -> fa" in out


def test_an_allowed_leaf_that_is_a_registered_generated_table_absent_from_the_checkout_is_kept(tmp_path, monkeypatch):
    # job 0104: tokenizer/impl/unicode_{nfc,table}_generated.mojo (generated, never committed) read as stale rows
    clean_tree(tmp_path)
    # lane w718: and a module the build writes (BUILD_WRITTEN: tokenizer/impl/unicode_steps_generated.mojo), read as a
    # stale row in a worktree no build has run in
    monkeypatch.setitem(lay.GENERATED, "src/stk/table_generated.mojo", ("tools/gen.py", "src/stk/pin.mojo"))
    monkeypatch.setattr(lay, "BUILD_WRITTEN", ("stk.written_generated",))
    write_data(tmp_path, leaves=[{"module": "stk/leaf.mojo", "reason": "r"},
                                 {"module": "stk/table_generated.mojo", "reason": "a generated table"},
                                 {"module": "stk/written_generated.mojo", "reason": "a table the build writes"},
                                 {"module": "stk/gone.mojo", "reason": "unregistered and absent"}])
    layering = lay.load(tmp_path)
    assert [p for p in layering.problems if "allowed leaf" in p[2]] == [
        ("map", "stk/gone.mojo", "(allowed leaf of stk: no such file)")]
    assert layering.leaves["stk/table_generated.mojo"] == "stk"
    assert layering.leaves["stk/written_generated.mojo"] == "stk"


# ---- the three layers of the floor (lane w55-layers): the inner core and the declared services


def add_layers(root, inner=None, services=()):
    """Add "inner_core" (a list of (module, reason) or of whole rows; None: no key) and "services" to the test data."""
    path = root / "tools" / "ops" / "layering.json"
    data = json.loads(path.read_text())
    if inner is not None:
        data["inner_core"] = {"modules": [row if isinstance(row, dict) else {"module": row[0], "reason": row[1]}
                                          for row in inner]}
    data["services"] = list(services)
    path.write_text(json.dumps(data, indent=1) + "\n")


def test_inner_a_floor_module_every_unit_compiles_needs_its_row(tmp_path):
    clean_tree(tmp_path)  # core/words.mojo is in the closure of all three unit roots
    assert lines(tmp_path) == []  # data without "inner_core": the layers are not judged
    add_layers(tmp_path, inner=[])
    found = lines(tmp_path)
    assert len(found) == 1 and found[0].startswith(
        "LAYERING inner core/words.mojo -> (compiled into every unit and not in inner_core"), found
    assert "e.g. capi/split/unit_alpha.mojo > core/words.mojo)" in found[0]
    add_layers(tmp_path, inner=[("core/words.mojo", "the words every unit reads")])
    assert lines(tmp_path) == []
    # a module only some units compile is not inner core, declared or not
    mod(tmp_path, "core/some.mojo")
    mod(tmp_path, "fb/model.mojo", "core.words", "core.some")
    assert lines(tmp_path) == []


def test_inner_the_inner_core_imports_only_itself(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "core/other.mojo")
    mod(tmp_path, "core/words.mojo", "core.other")
    add_layers(tmp_path, inner=[("core/words.mojo", "the words every unit reads")])
    found = lines(tmp_path)
    assert "LAYERING inner core/words.mojo -> core/other.mojo" in found
    # core/other.mojo is now in every unit too: the same file is also named as undeclared, with its chain
    assert any(line.startswith("LAYERING inner core/other.mojo -> (compiled into every unit") for line in found), found
    add_layers(tmp_path, inner=[("core/words.mojo", "the words"), ("core/other.mojo", "the other words")])
    assert lines(tmp_path) == []


def test_inner_an_inner_module_is_read_as_its_split_form(tmp_path):
    # the single form of an overlay imports the families; a split build compiles its split form, which is what is judged
    clean_tree(tmp_path)
    mod(tmp_path, "capi/split/unit_alpha.mojo", "fa.rows_alpha", "core.words", "core.resolve")
    mod(tmp_path, "capi/split/unit_beta.mojo", "fb.rows_beta", "core.resolve")
    mod(tmp_path, "capi/split/unit_stk.mojo", "stk.inner", "core.resolve")
    add_layers(tmp_path, inner=[("core/words.mojo", "the words"), ("core/resolve.mojo", "the resolver every unit asks")])
    assert lines(tmp_path) == []
    mod(tmp_path, "core/extra.mojo")
    mod(tmp_path, "capi/split/front/core/resolve.mojo", "core.words", "core.extra")
    assert "LAYERING inner core/resolve.mojo -> core/extra.mojo" in lines(tmp_path)


def test_inner_rows_state_a_reason_and_name_a_file(tmp_path):
    clean_tree(tmp_path)
    add_layers(tmp_path, inner=[("core/words.mojo", ""), ("core/gone.mojo", "was here"), ("fa/model.mojo", "a family's"),
                                {"module": "core/written_by_the_build.mojo", "reason": "generated", "absent_ok": True}])
    found = lines(tmp_path)
    assert "LAYERING map core/words.mojo -> (inner_core row: no reason; a module of the inner core states why every " \
           "unit needs it)" in found
    assert "LAYERING map core/gone.mojo -> (inner_core row: no such file; delete the row)" in found
    assert any(line.startswith("LAYERING map fa/model.mojo -> (inner_core row: a family's") for line in found), found
    assert not any("written_by_the_build" in line for line in found), found


def test_service_closed_imports_only_the_inner_core_itself_and_what_it_uses(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "core/codec.mojo", "core.words", "core.codec_text", "core.helper")
    mod(tmp_path, "core/codec_text.mojo", "core.words")
    mod(tmp_path, "core/helper.mojo", "core.door")
    mod(tmp_path, "core/door.mojo", "core.words")
    mod(tmp_path, "core/entry.mojo", "core.resolve", "core.words", "core.codec")
    inner = [("core/words.mojo", "the words")]
    codec = {"service": "codec", "closed": True, "modules": ["core/codec*.mojo"]}
    add_layers(tmp_path, inner=inner, services=[codec])
    assert lines(tmp_path) == ["LAYERING service core/codec.mojo -> core/helper.mojo"]
    helpers = {"service": "helpers", "modules": ["core/helper.mojo"]}
    add_layers(tmp_path, inner=inner, services=[dict(codec, uses=["helpers"]), helpers])
    assert lines(tmp_path) == []
    # a service the closed one does not name, an unknown one, a module in two services, a pattern with no file
    add_layers(tmp_path, inner=inner, services=[dict(codec, uses=["nowhere"]), helpers,
                                                {"service": "twice", "modules": ["core/helper.mojo", "core/none.mojo"]}])
    found = lines(tmp_path)
    assert "LAYERING service core/codec.mojo -> core/helper.mojo" in found
    assert "LAYERING map service:codec -> (uses 'nowhere', which is no service)" in found
    assert "LAYERING map core/helper.mojo -> (in services helpers and twice)" in found
    assert "LAYERING map core/none.mojo -> (service twice: no such file; delete the row)" in found


def test_service_never_reaches_a_module_it_does_not_compile_with_the_chain(tmp_path):
    clean_tree(tmp_path)
    mod(tmp_path, "core/codec.mojo", "core.words", "core.helper")
    mod(tmp_path, "core/helper.mojo", "core.door")
    mod(tmp_path, "core/door.mojo", "core.words")
    mod(tmp_path, "core/entry.mojo", "core.resolve", "core.words", "core.codec")
    inner = [("core/words.mojo", "the words")]
    never = {"service": "codec", "modules": ["core/codec.mojo"],
             "never": [{"module": "core/door.mojo", "reason": "reading bytes needs no door"}]}
    add_layers(tmp_path, inner=inner, services=[never])
    assert lines(tmp_path) == ["LAYERING service core/codec.mojo -> (service codec never compiles core/door.mojo: "
                               "reading bytes needs no door; chain core/codec.mojo > core/helper.mojo > core/door.mojo)"]
    mod(tmp_path, "core/helper.mojo")  # the edge is cut
    assert lines(tmp_path) == []
    # the split view: core/entry.mojo imports the resolver's single form, whose family imports a split build never
    # compiles; its split form imports core/words.mojo only
    seam = {"service": "entry", "modules": ["core/entry.mojo"],
            "never": [{"module": "fa/rows_alpha.mojo", "reason": "the resolver's rows are the units'"}]}
    add_layers(tmp_path, inner=inner, services=[seam])
    assert lines(tmp_path) == []
    mod(tmp_path, "capi/split/front/core/resolve.mojo", "core.words", "fa.rows_alpha")
    found = lines(tmp_path)
    assert any("service entry never compiles fa/rows_alpha.mojo" in line
               and "chain core/entry.mojo > core/resolve.mojo > fa/rows_alpha.mojo" in line for line in found), found


def test_service_a_package_initializer_no_file_imports_is_read(tmp_path):
    # a package initializer is compiled with its package and is the import of no file: a declared one is a root of the walk
    clean_tree(tmp_path)
    mod(tmp_path, "stk/__init__.mojo", "stk.inner")
    init = {"service": "initializers", "modules": ["stk/__init__.mojo"],
            "never": [{"module": "stk/inner.mojo", "reason": "an initializer re-exports nothing heavy"}]}
    add_layers(tmp_path, inner=[("core/words.mojo", "the words")], services=[init])
    found = lines(tmp_path)
    assert len(found) == 1 and "service initializers never compiles stk/inner.mojo" in found[0], found
    mod(tmp_path, "stk/__init__.mojo")
    assert lines(tmp_path) == []


def test_layers_table_and_report(tmp_path, capsys):
    clean_tree(tmp_path)
    mod(tmp_path, "core/codec.mojo", "core.words")
    mod(tmp_path, "core/entry.mojo", "core.resolve", "core.words", "core.codec")
    add_layers(tmp_path, inner=[("core/words.mojo", "the words")],
               services=[{"service": "codec", "modules": ["core/codec.mojo"]}])
    out_path = tmp_path / "layers.tsv"
    assert lay.main(["--root", str(tmp_path), "--workers", "1", "--layers", str(out_path)]) == 0
    capsys.readouterr()
    rows = [line.split("\t") for line in out_path.read_text().splitlines()]
    assert rows[0] == ["module", "layer", "units", "unit_roots"]
    by_module = {r[0]: r[1:] for r in rows[1:]}
    assert by_module["core/words.mojo"] == ["inner", "3", "3"]
    assert by_module["core/codec.mojo"] == ["service:codec", "0", "3"]
    assert by_module["core/entry.mojo"] == ["shared", "0", "3"]
    assert by_module["capi/split/unit_alpha.mojo"][0] == "family:fa"
    assert "fa/model.mojo" not in by_module  # the table is the floor's
    assert lay.main(["--root", str(tmp_path), "--workers", "1", "--report"]) == 0
    assert "inner core: 1 modules declared; 1 declared services over 1 modules" in capsys.readouterr().out


def test_the_repository_layers_data_holds(tmp_path):
    # the checked-in inner core and services: every row states its reason and names a file of this checkout (or says
    # absent_ok), no module is in two layers, every used service exists
    layering = lay.load(ROOT)
    bad = [p for p in layering.problems if "inner_core" in p[2] or "service" in p[1] + p[2] or "never" in p[2]]
    assert not bad, bad
    assert layering.inner_declared and len(layering.inner) >= 26
    assert "core/split_unit.mojo" in layering.inner and "core/member_host_door.mojo" not in layering.inner
    assert layering.service_of["core/archive_member_common.mojo"] == "model-file"
    data = json.loads((ROOT / lay.DATA).read_text())
    assert list(data)[-1] == "family_in_core"  # write_classes rewrites the data's last key in place
    for row in data["services"]:
        for item in row.get("never", []):
            assert item["reason"], item


def test_the_repository_data_holds_its_own_shape():
    # the checked-in data and unit map load, every unit of the map has one family or stack, every leaf exists
    layering = lay.load(ROOT)
    assert not [p for p in layering.problems if p[1].startswith("unit:")], layering.problems
    assert not [p for p in layering.problems if "allowed leaf" in p[2]], layering.problems
    for row in json.loads((ROOT / lay.DATA).read_text())["stacks"]:
        for leaf in row["leaves"]:
            assert leaf["reason"], leaf


# THE ERROR WORDS (the `words` rule): the literals of an Error( call and the schema's refusal texts.

_MOJO_WORDS = '''
def f(x: Int) raises:
    # a comment may say DEVIATION 12 and lane x
    """A docstring may say DEVIATION 13, IDENTITY_PATHS row 2 and lane y."""
    comptime assert x > 0, "a build message may say DEVIATION 14"
    if x == 1:
        raise Error(
            "f: x is one"
            + String(x) + " (DEVIATION 15)"
        )
    if x == 2:
        raise Error("f: the " + "lane is wrong")
    var e = NativeDescriptorError("not an Error( call: DEVIATION 16")
    return
'''


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_error_literals_reads_only_the_strings_of_error_calls():
    found = lay.error_literals(_MOJO_WORDS)
    texts = [t for _line, t in found]
    assert texts == ["f: x is one", " (DEVIATION 15)", "f: the ", "lane is wrong"], found
    assert [line for line, _t in found] == [8, 9, 12, 12], found


def test_error_words_names_the_file_line_and_word(tmp_path):
    _write(tmp_path, "src/fam/run.mojo", _MOJO_WORDS)
    _write(tmp_path, "src/fam/checks/prog.mojo", 'def g() raises:\n    raise Error("DEVIATION 1")\n')
    _write(tmp_path, "src/fam/gate.mojo", 'def main() raises:\n    raise Error("lane 2 RUN OWED")\n')
    found = [lay.line_of(v) for v in lay.error_words(tmp_path, 1)]
    assert found == ['LAYERING words src/fam/run.mojo:9 -> DEVIATION in "(DEVIATION 15)"',
                     'LAYERING words src/fam/run.mojo:12 -> lane in "lane is wrong"'], found


def test_error_words_reads_the_schema_refusal_texts_only(tmp_path):
    schema = {"params": [{"name": "p", "note": "lane x, DEVIATION 3 (a note is not read)", "text_read": "float",
                          "refuse_text": "p is refused (DEVIATION 4)",
                          "kind_texts": ["", "TypeError: p must be an int (2026-12-01)"],
                          "refused": {"auto": "auto is refused; this lane has none"},
                          "min": {"value": 0, "text": "p must be >= 0"}}]}
    _write(tmp_path, "src/core/schema/fam.json", json.dumps(schema, indent=1))
    _write(tmp_path, "src/core/schema/verify_lanes.d/G1.json", json.dumps({"text": "the lane ran (verify's unit)"}))
    words = sorted(v[2].split(" in ")[0] for v in lay.error_words(tmp_path, 1))
    assert words == ["2026-12-01", "DEVIATION", "lane"], words


def test_error_words_refuses_a_source_file_name_and_a_path_of_the_checkout(tmp_path):
    _write(tmp_path, "src/fam/impl/knn.mojo", "def h():\n    pass\n")
    _write(tmp_path, "src/fam/run.mojo", 'def g(x: Int) raises:\n'
           '    if x == 0:\n        raise Error("ValueError: k must be >= 1 (knn.mojo:12)")\n'
           '    if x == 1:\n        raise Error("refused by name (arima.pyx:310)")\n'
           '    if x == 2:\n        raise Error("see the ball cover in fam/impl/")\n'
           '    if x == 3:\n        raise Error("n_samples/n_features must be > 1; read tokenizer.json, v1.5")\n'
           '    if x == 4:\n        raise Error("listed in NOT_IMPLEMENTED.tsv")\n'
           '    if x == 5:\n        raise Error("qn.h: softmax invalid C; self.c and e.g. are words")\n')
    _write(tmp_path, "src/core/schema/fam.json",
           json.dumps({"refuse_text": "p is refused (tools/ops/gen.py --record)", "doc": "x.mojo is not read"}))
    # a verify schema's text value is its fixture's data: a file name there passes
    _write(tmp_path, "src/core/schema/verify_lanes.d/G2.json", json.dumps({"text": "{verify_dir}/ranks.tsv"}))
    found = [lay.line_of(v) for v in lay.error_words(tmp_path, 1)]
    assert [f.split(" in ")[0] for f in found] == [
        "LAYERING words src/core/schema/fam.json:1 -> tools/ops/gen.py",
        "LAYERING words src/fam/run.mojo:3 -> knn.mojo",
        "LAYERING words src/fam/run.mojo:5 -> arima.pyx",
        "LAYERING words src/fam/run.mojo:7 -> fam/impl/",
        "LAYERING words src/fam/run.mojo:11 -> NOT_IMPLEMENTED.tsv",
        "LAYERING words src/fam/run.mojo:13 -> qn.h"], found


def test_error_words_splits_files_across_workers_with_the_same_answer(tmp_path):
    for k in range(lay.WORDS_CHUNK + 3):
        _write(tmp_path, "src/fam/m%03d.mojo" % k, 'def g() raises:\n    raise Error("audit %d")\n' % k)
    one = lay.error_words(tmp_path, 1)
    two = lay.error_words(tmp_path, 2)
    assert one == two and len(one) == lay.WORDS_CHUNK + 3, (len(one), len(two))


def test_the_repository_has_no_error_words():
    # the merge check's own verdict on this checkout: a raise text or a schema refusal with an internal word fails
    found = [lay.line_of(v) for v in lay.error_words(ROOT, 1)]
    assert not found, "\n".join(found[:40])
