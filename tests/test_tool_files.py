"""Each tool is whole in one file (17 Dec 2026): what the planner reads, its settings, its checks, the code that runs it, and what
the user sees. Complex mode's four tools were moved out of app/tools.py; the planner must get exactly what v1.0.8 sent, or its
plans change without anyone measuring them (tests/golden/complex_planner_v1.0.9.json, built on the made-up store). v1.0.9 (18 Dec
2026): the sql tool (skills/sql_rows.py) added to the list and its rule, measured on the complex-mode recheck before release; v1.0.8's
reference is kept beside it."""
import importlib
import json
from pathlib import Path

from tests.test_tools import _store

GOLDEN = json.loads((Path(__file__).parent / "golden" / "complex_planner_v1.0.9.json").read_text())


def test_complex_modes_planner_gets_exactly_the_reference():
    from app.skills.complex import skill
    assert skill.SYSTEM == GOLDEN["SYSTEM"], "the planner's instructions changed: measure the plans before changing the reference"
    assert json.dumps(skill.plan_schema(_store())) == json.dumps(GOLDEN["schema"]), "the step schema changed (settings or their order)"


def test_the_planners_tool_list_is_the_tools_own_descriptions():
    from app.skills.complex import skill
    for t in skill.TOOL_LIST:
        assert t.description in skill.SYSTEM, t.name
        assert t.description.startswith(t.name + " ("), "the planner reads each tool by its name"
    assert "Tools: " + "; ".join(t.description for t in skill.TOOL_LIST) + ". " in skill.SYSTEM


def test_each_tool_has_its_description_settings_checks_and_code_in_its_own_file():
    from app.skills.complex import skill
    for t in skill.TOOL_LIST:
        mod = importlib.import_module(f"app.skills.complex.{t.name}")
        assert mod.TOOL is t, f"{t.name} is defined in {t.name}.py"
        assert t.run and t.check and t.step_text and t.fields, t.name
        assert t.run.__module__ == mod.__name__, f"{t.name}'s code is in its own file"
    # every setting the planner can fill is some tool's (or a step's own: id, tool, within, ask)
    props = skill.plan_schema(_store())["properties"]["steps"]["items"]["properties"]
    owned = {f for t in skill.TOOL_LIST for f in t.fields} | set(skill.OWN_FIELDS)
    assert set(props) == owned


def test_there_is_no_second_place_for_a_tool():
    try:
        importlib.import_module("app.tools")
    except ModuleNotFoundError:
        return
    raise AssertionError("app/tools.py is back: a tool's description and code belong in its own file")
