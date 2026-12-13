# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_layering.py: each rule fails on a small tree and passes on its clean form; an allowed leaf of a
stack may be linked directly; the data's own problems are reported (lane split-build round 3, sub-lane
split-layering)."""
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
    assert "LAYERING a core/words.mojo -> fa/model.mojo" in out and "a=1 b=0 c=0 d=0 leaf=0 map=0" in out
    assert lay.main(["--root", str(tmp_path), "--workers", "1", "--report"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("check_layering report: a=1 b=0") and "floor -> fa" in out


def test_an_allowed_leaf_that_is_a_registered_generated_table_absent_from_the_checkout_is_kept(tmp_path, monkeypatch):
    # job 0104: tokenizer/impl/unicode_{nfc,table}_generated.mojo (generated, never committed) read as stale rows
    clean_tree(tmp_path)
    monkeypatch.setitem(lay.GENERATED, "src/stk/table_generated.mojo", ("tools/gen.py", "src/stk/pin.mojo"))
    write_data(tmp_path, leaves=[{"module": "stk/leaf.mojo", "reason": "r"},
                                 {"module": "stk/table_generated.mojo", "reason": "a generated table"},
                                 {"module": "stk/gone.mojo", "reason": "unregistered and absent"}])
    layering = lay.load(tmp_path)
    assert [p for p in layering.problems if "allowed leaf" in p[2]] == [
        ("map", "stk/gone.mojo", "(allowed leaf of stk: no such file)")]
    assert layering.leaves["stk/table_generated.mojo"] == "stk"


def test_the_repository_data_holds_its_own_shape():
    # the checked-in data and unit map load, every unit of the map has one family or stack, every leaf exists
    layering = lay.load(ROOT)
    assert not [p for p in layering.problems if p[1].startswith("unit:")], layering.problems
    assert not [p for p in layering.problems if "allowed leaf" in p[2]], layering.problems
    for row in json.loads((ROOT / lay.DATA).read_text())["stacks"]:
        for leaf in row["leaves"]:
            assert leaf["reason"], leaf
