"""The skills (app/skills): one shape for every kind of work a question can be taken into, and complex mode's entrance exactly as it
was in main.py before it moved (15 Dec 2026). No database or model calls."""
import inspect

from app import config, main, skills
from app.skills.complex import COMPLEX


def _turn(**kw):
    base = dict(body=None, question="How many MEPs?", rt={}, history=[], store=None, ticked="auto", user_filters={}, timings={},
                t0=0.0, may_split=True, pieces=[])
    return skills.Turn(**{**base, **kw})


def _ask(capability="members_table", answerable=True):
    return {"text": "x", "capability": capability, "answerable": answerable}


def test_complex_mode_takes_several_asks_or_a_long_question(monkeypatch):
    monkeypatch.setattr(config, "TOOL_LOOP", True)
    assert skills.chosen(_turn(pieces=[{"question": "a"}, {"question": "b"}])) is COMPLEX
    assert skills.chosen(_turn(question=" ".join(["word"] * 40))) is COMPLEX, "a long question, as parts.should_split"
    assert skills.chosen(_turn()) is None, "one short ask: the ordinary way"
    assert skills.chosen(_turn(pieces=[{"question": "a"}], may_split=False)) is None, "a name to choose first, or illegal"
    monkeypatch.setattr(config, "TOOL_LOOP", False)
    assert skills.chosen(_turn(pieces=[{"question": "a"}])) is None, "MAIA_TOOL_LOOP=0 turns it off"


def test_complex_mode_rescues_an_unfinished_search(monkeypatch):
    monkeypatch.setattr(config, "TOOL_LOOP", True)
    assert skills.rescuer(_turn(), missing=[_ask()]) is COMPLEX, "an ask left without material"
    assert skills.rescuer(_turn(), missing=[_ask("write")]) is None, "an ask written from the others' findings needs no search"
    assert skills.rescuer(_turn(), missing=[_ask(answerable=False)]) is None
    assert skills.rescuer(_turn(), nothing_found=True) is COMPLEX
    assert skills.rescuer(_turn(may_split=False), nothing_found=True) is None


def test_every_skill_has_the_shape():
    for s in skills.SKILLS:
        assert isinstance(s, skills.Skill) and s.name != "skill"
        assert inspect.iscoroutinefunction(s.run)
        assert type(s).applies is not skills.Skill.applies, f"{s.name} must say when it applies"


def test_main_reaches_complex_mode_only_through_the_skills():
    """The entrance is the skill's (one place), never a call to the loop from main.py (it had three, 4-9 Dec 2026)."""
    src = inspect.getsource(main)
    assert "tools.run(" not in src and "prepare_loop" not in src
    assert src.count("skills.chosen(") == 1 and src.count("skills.rescuer(") == 2
    kit = main._kit()
    assert {"search", "write", "carried_who", "covered", "limit_line"} <= set(vars(kit))
