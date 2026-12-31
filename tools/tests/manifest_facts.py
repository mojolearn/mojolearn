# SPDX-License-Identifier: Apache-2.0
"""THE CORE'S FACTS FOR THE TEMPLATE TESTS' SMALL MANIFESTS (agent task w281).

Every language's `render` refuses a manifest without the core's facts (tools/ops/adapter_templates/plan.py
MANIFEST_FACTS, VERIFY_FACTS: the vendor words, the operation codes, the operations that change no state, the 32-bit
integer names, the verify test's argument name and the every-test lane word). The template tests build small
manifests by hand; each test file's `manifest` helper takes these facts from here, the one place, read from the
generated manifest src/capi/mojolearn_api.json (tools/ops/gen_member_schema.py writes it; its --check keeps it current),
so a test never carries a hand copy of a table the core owns.

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import manifest_facts
    m = manifest_facts.with_facts({...})       # every fact the dict does not set itself
"""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "src" / "capi" / "mojolearn_api.json"
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import plan  # noqa: E402

_FACTS = {}


def error_identifiers():
    """The core's table of what a refusal is, by the generator's own reader of it (it is what the manifest is written with)."""
    import gen_member_schema  # (ten thousand lines: read only by a test process whose manifest is from before the fact)
    return gen_member_schema.error_identifier_rows()


#: a fact younger than the checkout's generated manifest may be: the generator's function that makes it
MADE_BY = {"error_identifiers": error_identifiers}


def facts():
    """{fact: value} of every plan.MANIFEST_FACTS and plan.VERIFY_FACTS key, as the generated manifest states it (read
    once per test process; a copy each call, so no test changes another's)."""
    if not _FACTS:
        real = json.loads(MANIFEST.read_text())
        for key in list(plan.MANIFEST_FACTS) + list(plan.VERIFY_FACTS):
            _FACTS[key] = MADE_BY[key]() if key not in real and key in MADE_BY else real[key]
    return copy.deepcopy(_FACTS)


def with_facts(manifest):
    """`manifest` with every fact it does not set itself (a test that sets one keeps its own value); answers it."""
    for key, value in facts().items():
        manifest.setdefault(key, value)
    return manifest
