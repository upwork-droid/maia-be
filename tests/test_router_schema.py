"""The router's strict schema as OpenAI takes it (offline): no " or \\ in any enum string, whatever names the data brings, and the
reply mapped back to the real names. Two Latvian party names with quotes made every question fail with a 400 (27 Nov).

  cd maia-be && ../.venv/bin/python -m pytest tests/test_router_schema.py -q
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import router  # noqa: E402

ENUMS = {"party": ['Nacionālā apvienība "Visu Latvijai!" - "Tēvzemei un Brīvībai/LNNK"', '"Saskaņa" sociāldemokrātiskā partija',
                   "Back\\slash list", "Lega"],
         "ep_group": ['Group "X"'], "member_state": ["Latvia"], "gender": ["female"], "tobacco_seat": ["Industry ties · strong"]}


def enum_strings(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "enum":
                yield from (x for x in v if isinstance(x, str))
            else:
                yield from enum_strings(v)
    elif isinstance(node, list):
        for x in node:
            yield from enum_strings(x)


def test_no_quote_or_backslash_in_any_enum():
    bad = [x for x in enum_strings(router.schema(ENUMS)) if '"' in x or "\\" in x]
    assert bad == []


def test_reply_maps_back_to_the_real_names():
    real = router.unwire(ENUMS)
    for name in ENUMS["party"] + ENUMS["ep_group"]:
        assert real[router.wire(name)] == name
