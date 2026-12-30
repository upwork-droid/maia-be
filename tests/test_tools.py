"""Plan, check, run (complex mode: app/skills/complex/), with a stub planner, router and search: no database or model calls. Made-up members only.
Each test pins a rule of the design, so a later change can't quietly undo it: groups travel as data (step references), a request
narrows its group and never widens it, the plan is checked before anything runs (and sent back once with the reasons), ALL is
refused once when the question names a group, steps that mean the same run once, independent steps run together, and no step
starts after the time limit."""
import asyncio
import re
import time
from types import SimpleNamespace

STATES = ["Exampleland", "Otherland", "Thirdland"]
EMPTY = {"member_state": [], "member_state_except": [], "ep_group": [], "ep_group_except": [], "party": [], "party_except": [],
         "gender": [], "tobacco_category": [], "tobacco_category_except": [], "committee": [], "tobacco_searched": None,
         "with_tobacco_evidence": None, "file": None, "part": None, "by": None, "material": None, "request": None, "ask": None}


def step(sid, tool, within, **kw):
    return {"id": sid, "tool": tool, "within": within, **EMPTY, **kw}


def _store():
    members = [{"member_id": f"m{i}", "name_en": f"Example MEMBER{i}", "member_state_name": STATES[i % 3], "ep_group": f"Group {i % 2}",
                "party": f"Party {i % 4}", "gender": "female" if i % 2 else "male",
                "tobacco_seat": "Industry ties · strong" if i < 6 else "Searched: unclear / no position", "tobacco_searched": i < 12}
               for i in range(18)]
    votes = [{"m": m["member_id"], "position": "against" if i % 3 == 0 else "for"} for i, m in enumerate(members)]

    def q(sql, params=None):
        if "MIN(date)" in sql:
            return [{"f": "Example file", "lo": "2026-06-17", "hi": "2026-06-17"}]
        if "AS f FROM votes" in sql:
            return [{"f": "Example file"}]
        if "FROM votes" in sql:
            return votes
        if "FROM committees" in sql:
            return [{"member_id": "m1"}, {"member_id": "m2"}]
        if "WHERE tobacco_searched" in sql:
            return [{"member_id": m["member_id"]} for m in members if m["tobacco_searched"]]
        if "tobacco_evidence_items" in sql:
            return [{"member_id": f"m{i}"} for i in range(9)]
        return []
    return SimpleNamespace(role="mep", members=members, by_id={m["member_id"]: m for m in members},
                           enums={"party": sorted({m["party"] for m in members}), "ep_group": ["Group 0", "Group 1"],
                                  "member_state": STATES, "gender": ["female", "male"],
                                  "tobacco_seat": sorted({m["tobacco_seat"] for m in members})},
                           committee_codes={"ENVI": "Environment"}, q=q)


def _run(monkeypatch, plans, rt=None, reading=None, t0=None, tables=None, rows=None, progress=None, conditions=None):
    """Runs plan-check-run with the planner's plans scripted (the first, then the corrected one). -> (results, trace, searched routes,
    planner messages)."""
    from app import llm, populations, router, scope
    from app.skills.complex import run_request, skill as tools
    store = _store()
    plans = list(plans)
    asked = []

    async def complete_json(messages, schema, name="route", model=None, effort=None):
        if name == "ask_conditions":   # which asks the question's conditions belong to (scripted)
            return conditions or {"asks": []}
        asked.append(list(messages))
        return {"steps": plans.pop(0) if plans else []}

    async def route(question, *a, **kw):
        out = {"query_type": "topic_search", "member_ids": [], "topic_keywords": ["example topic"], "suggested_sources": [],
               "platform": [], "sentiment": [], "date_from": None, "date_to": None, "table": None, "standalone_question": question}
        out.update((reading or {}).get(question.split(":")[-1].strip(), {}))
        return out
    searched = []

    async def search(bound):
        searched.append(bound)
        await asyncio.sleep(0.05)
        table = (tables or {}).get(bound.get("standalone_question") or "")
        return {"passages": [{"member_id": i} for i in bound.get("member_ids") or []], "comments": [], "members": [], "stakeholders": [],
                "table": table, "query_type": bound["query_type"], "sources_used": [], "filters_used": {}}
    monkeypatch.setattr(llm, "complete_json", complete_json)
    monkeypatch.setattr(router, "route", route)
    monkeypatch.setattr(run_request, "fixed_reply", lambda rt_, res: None)
    monkeypatch.setattr(scope, "FINAL_VOTE_MARKS", ["example mark"])
    row_ids = rows or [["m0", "m3"]]
    monkeypatch.setattr(populations, "options", lambda result, store_, n: [{"ref": f"part:{n}:row:{i}", "ids": ids}
                                                                          for i, ids in enumerate(row_ids, 1)])
    body = SimpleNamespace(known_names={}, filters=SimpleNamespace(member_id=[]))
    results, trace = asyncio.run(tools.run_plan("An example question", rt or {"asks": []}, [], store, search,
                                           time.perf_counter() if t0 is None else t0, [], body, progress))
    return results, trace, searched, asked


def test_a_vote_group_reaches_the_search(monkeypatch):
    """"commenters of the MEPs who voted against": the votes step makes the group, the search runs on exactly it."""
    plan = [step("s1", "votes", "ALL", file="Example file", part="final"),
            step("s2", "search", "s1.against", material="comments", request="tobacco taxes")]
    _, trace, searched, _ = _run(monkeypatch, [plan])
    assert sorted(searched[-1]["member_ids"]) == sorted(f"m{i}" for i in range(0, 18, 3))
    out = next(s for s in trace["steps"] if s["id"] == "s1")["out"]
    assert out[".against"] == 6 and out[".for"] == 12


def test_except_and_narrowing_inside_a_group(monkeypatch):
    plan = [step("s1", "find_members", "ALL", member_state_except=["Otherland"]),
            step("s2", "find_members", "s1", member_state=["Thirdland"])]
    _, trace, _, _ = _run(monkeypatch, [plan])
    assert trace["steps"][0]["out"]["size"] == 12 and trace["steps"][1]["out"]["size"] == 6


def test_a_search_stays_inside_its_group(monkeypatch):
    """The request's own member filter can only narrow the group; sharing nobody searches nothing (an empty member list would mean
    every MEP)."""
    reading = {"narrow": {"member_ids": ["m0", "m1", "m17"]}, "elsewhere": {"member_ids": ["m17"]}}
    plan = [step("s1", "find_members", "ALL", member_state=["Exampleland"]),
            step("s2", "search", "s1", material="comments", request="narrow"),
            step("s3", "search", "s1", material="own_posts", request="elsewhere")]
    _, trace, searched, _ = _run(monkeypatch, [plan], reading=reading)
    assert len(searched) == 1 and searched[0]["member_ids"] == ["m0"]
    assert "nothing searched" in next(s for s in trace["steps"] if s["id"] == "s3")["out"]["note"]


def test_a_bad_plan_is_sent_back_once_with_the_reasons(monkeypatch):
    """A forward reference and a group the step doesn't make are refused before anything runs; the corrected plan runs."""
    bad = [step("s1", "search", "s2", material="comments", request="x"), step("s2", "find_members", "ALL", member_state=["Exampleland"]),
           step("s3", "search", "s2.against", material="comments", request="y")]
    good = [step("s1", "find_members", "ALL", member_state=["Exampleland"]), step("s2", "search", "s1", material="comments", request="x")]
    _, trace, searched, asked = _run(monkeypatch, [bad, good])
    assert len(asked) == 2 and "can't run yet" in asked[1][-1]["content"]
    assert any("neither ALL" in p for p in trace["problems"][0]) and any("not 's2.against'" in p for p in trace["problems"][0])
    assert len(searched) == 1 and len(searched[0]["member_ids"]) == 6


def test_all_is_refused_once_when_the_question_names_a_group(monkeypatch):
    plan = [step("s1", "search", "ALL", material="comments", request="x")]
    _, trace, searched, asked = _run(monkeypatch, [plan, plan], rt={"asks": [], "member_state": ["Exampleland"]})
    assert "about a group of MEPs" in trace["problems"][0][0], "first: sent back with the reason"
    assert len(asked) == 2 and len(searched) == 1 and not searched[0]["member_ids"], "kept after being told: every MEP on purpose"


def test_all_is_fine_when_the_question_names_no_group(monkeypatch):
    _, trace, searched, asked = _run(monkeypatch, [[step("s1", "search", "ALL", material="comments", request="x")]])
    assert len(asked) == 1 and not trace["problems"] and len(searched) == 1


def test_steps_that_mean_the_same_run_once(monkeypatch):
    reading = {"first wording": {"topic_keywords": ["tobacco", "taxes"]}, "second wording": {"topic_keywords": ["tobacco", "taxes", "excise"]},
               "other topic": {"topic_keywords": ["farming"]}}
    plan = [step("s1", "search", "ALL", material="comments", request="first wording"),
            step("s2", "search", "ALL", material="comments", request="second wording"),
            step("s3", "search", "ALL", material="comments", request="other topic")]
    _, _, searched, _ = _run(monkeypatch, [plan], reading=reading)
    assert len(searched) == 2, "a reworded search runs once; another topic runs"


def test_independent_steps_run_together(monkeypatch):
    plan = [step(f"s{k}", "search", "ALL", material="comments", request=f"topic {k}") for k in range(1, 5)]
    reading = {f"topic {k}": {"topic_keywords": [f"t{k}"]} for k in range(1, 5)}
    t = time.perf_counter()
    _, _, searched, _ = _run(monkeypatch, [plan], reading=reading)
    assert len(searched) == 4 and time.perf_counter() - t < 0.15, "four searches of 0.05 s each, in one wave"


def test_a_table_gives_its_listed_and_top_groups(monkeypatch):
    rows = [{"name_en": "Example MEMBER4"}, {"name_en": "Example MEMBER7"}]
    tables = {"rank": {"target": "members", "metric": "list", "rows": rows, "totals": {"members": 2}}}
    plan = [step("s1", "table", "ALL", request="rank"), step("s2", "search", "s1.listed", material="comments", request="x"),
            step("s3", "search", "s1.top", material="own_posts", request="y")]
    _, _, searched, _ = _run(monkeypatch, [plan], reading={"rank": {"query_type": "count_rank", "topic_keywords": []},
                                                           "y": {"topic_keywords": ["y"]}}, tables=tables)
    assert {tuple(sorted(s["member_ids"])) for s in searched[1:]} == {("m4", "m7"), ("m0", "m3")}


def test_a_step_behind_a_failed_one_is_skipped_never_widened(monkeypatch):
    plan = [step("s1", "table", "ALL", request="no table here"), step("s2", "search", "s1.listed", material="comments", request="x")]
    _, trace, searched, _ = _run(monkeypatch, [plan])
    assert len(searched) == 1 and trace["skipped"] == ["s2"]


def test_no_step_starts_after_the_time_limit(monkeypatch):
    from app import config
    results, trace, searched, _ = _run(monkeypatch, [[step("s1", "search", "ALL", material="comments", request="x")]],
                                       t0=time.perf_counter() - config.PARTS_START_BY_S - 1)
    assert trace["stopped"] == "time" and not searched and not results


def test_the_step_limit_leaves_room_for_a_step_and_the_answer():
    """9 Dec 2026: no step started after a fixed 60 s, set for the old 90 s limit and never raised when the request limit became 300 s;
    a long question's comment searches were skipped with 4 minutes left. The start limit comes from the request limit."""
    from app import config
    assert config.PARTS_START_BY_S == config.REQUEST_LIMIT_S - config.ANSWER_WRITE_S - config.STEP_MAX_S > 60


def test_the_steps_never_show_a_plans_own_names(monkeypatch):
    """Users read "the MEPs of s1.for" in the steps (9 Dec 2026): a group not made yet (the plan as it starts, a step skipped) is
    named from the step that makes it."""
    from app import config
    shown = []
    plan = [step("s1", "votes", "ALL", file="Example file", part="final"),
            step("s2", "search", "s1.for", material="comments", request="x"),
            step("s3", "table", "ALL", request="most commented on"), step("s4", "search", "s3.listed", material="comments", request="y")]
    _run(monkeypatch, [plan], progress=shown.append, t0=time.perf_counter() - config.PARTS_START_BY_S - 1)
    texts = [x["text"] for e in shown for x in (e.get("steps") or [e]) if x.get("text")]
    assert texts and not [t for t in texts if re.search(r"\bs\d+\b", t)], texts
    assert any("the MEPs who voted for on Example file" in t for t in texts)
    assert any("the MEPs listed by: most commented on" in t for t in texts)


def test_a_list_of_members_is_shown_whole_from_the_data():
    """A question asking for a list gets every listed MEP as the answer's first block (main.member_list), from the table: never the
    model's choice of prose or table (14 rows came out as prose, 4 Dec 2026)."""
    from app.main import member_list
    store = _store()
    rows = [{"name_en": m["name_en"]} for m in store.members[:14]]
    shown = member_list({"target": "members", "metric": "list", "rows": rows}, store)
    assert shown.startswith("**The 14 MEPs**") and all(m["name_en"] in shown for m in store.members[:14])
    assert shown.count("\n| ") - 1 == 14
    assert member_list({"target": "members", "metric": "count", "rows": [{"ep_group": "Group 0", "n": 3}]}, store) is None
    assert member_list({"target": "members", "metric": "list", "rows": rows + [{"name_en": "Nobody KNOWN"}]}, store) is None


def test_who_conditions_on_other_steps_are_moved_into_find_members(monkeypatch):
    """A condition on who written on a table or search step (where it did nothing) becomes a find_members step of its own, and the
    step works within it: no round trip, and the step is never dropped (8 Dec 2026: c-paste-03's strong-ties ask was lost when the
    corrected plan made the same mistake and the step was dropped)."""
    plan = [step("s2", "search", "ALL", material="comments", request="x", member_state_except=["Exampleland"])]
    _, trace, searched, asked = _run(monkeypatch, [plan])
    assert len(asked) == 1 and not trace["problems"], "repaired, not sent back"
    assert trace["repaired"] == ["s2: member_state_except moved into s2_who (find_members)"]
    assert len(searched) == 1 and len(searched[0]["member_ids"]) == 12
    from app.skills.complex import skill as tools
    fixed, _ = tools.repair([step("t1", "table", "s1.against", request="count", tobacco_category=["Industry ties · strong"])])
    assert [(x["id"], x["tool"], x["within"]) for x in fixed] == [("t1_who", "find_members", "s1.against"), ("t1", "table", "t1_who")]
    assert fixed[0]["tobacco_category"] == ["Industry ties · strong"] and fixed[1]["tobacco_category"] == []


def test_a_votes_step_hands_on_the_groups_with_the_most_votes_of_a_position(monkeypatch):
    """"the five member states that cast the most votes against" (c-brief-01): s1.against.top:K from a votes step with `by`."""
    plan = [step("s1", "votes", "ALL", file="Example file", part="final", by=["member_state"]),
            step("s2", "search", "s1.against.top:1", material="comments", request="x")]
    _, trace, searched, asked = _run(monkeypatch, [plan])
    assert len(asked) == 1 and not trace["problems"]
    against = [f"m{i}" for i in range(0, 18, 3)]                         # m0 m3 m6 m9 m12 m15
    by_state = {}
    for i in against:
        by_state.setdefault(STATES[int(i[1:]) % 3], []).append(i)
    best = max(by_state.values(), key=len)
    assert sorted(searched[-1]["member_ids"]) == sorted(best)
    from app.skills.complex import skill as tools
    no_by = [step("s1", "votes", "ALL", file="Example file", part="final"), step("s2", "search", "s1.against.top:1", material="comments", request="x")]
    assert any("not 's1.against.top:1'" in p for p in tools.check(no_by, [], False)), "only a votes step with `by` ranks groups"


def test_a_plan_keeping_in_what_the_question_leaves_out_is_sent_back(monkeypatch):
    """The question's first reading leaves Exampleland out (member_state_except); a plan that keeps it in is sent back."""
    bad = [step("s1", "find_members", "ALL", member_state=["Exampleland"]), step("s2", "search", "s1", material="comments", request="x")]
    good = [step("s1", "find_members", "ALL", member_state_except=["Exampleland"]), step("s2", "search", "s1", material="comments", request="x")]
    _, trace, searched, asked = _run(monkeypatch, [bad, good], rt={"asks": [], "member_state_except": ["Exampleland"],
                                                                  "member_state": ["Otherland", "Thirdland"]})
    assert len(asked) == 2 and "the question leaves it out" in trace["problems"][0][0]
    assert len(searched) == 1 and not {"m0", "m3"} & set(searched[0]["member_ids"])


def test_find_members_with_no_condition_is_refused(monkeypatch):
    """No condition is just the group it works within: every MEP on ALL (4 Dec 2026: a named MEP searched as all 719)."""
    bad = [step("s1", "find_members", "ALL"), step("s2", "search", "s1", material="comments", request="x")]
    good = [step("s1", "find_members", "ALL", member_state=["Exampleland"]), step("s2", "search", "s1", material="comments", request="x")]
    _, trace, searched, asked = _run(monkeypatch, [bad, good], rt={"asks": [], "member_names": ["Example MEMBER0"], "member_ids": ["m0"]})
    assert len(asked) == 2 and "no condition" in trace["problems"][0][0] and len(searched[0]["member_ids"]) == 6
    # a question about everyone: "find everyone" is harmless and runs
    _, trace, searched, asked = _run(monkeypatch, [bad])
    assert len(asked) == 1 and not trace["problems"] and len(searched) == 1


def test_categories_the_question_does_not_name_are_sent_back_once(monkeypatch):
    extra = [step("s1", "find_members", "ALL", tobacco_category=["Industry ties · strong", "Searched: unclear / no position"]),
             step("s2", "search", "s1", material="comments", request="x")]
    _, trace, searched, asked = _run(monkeypatch, [extra, extra], rt={"asks": [], "tobacco_seat": ["Industry ties · strong"]})
    assert len(asked) == 2 and "doesn't name" in trace["problems"][0][0], "first: sent back"
    assert len(searched) == 1 and len(searched[0]["member_ids"]) == 18, "kept after being told: taken as meant"


def test_votes_can_be_broken_down_by_group(monkeypatch):
    """"did the Socialists split?": the vote table is asked by position AND by EP group (only by position, the per-group counts
    never reached the answer, 4 Dec 2026)."""
    plan = [step("s1", "votes", "ALL", file="Example file", part="final", by="ep_group")]
    _, _, searched, _ = _run(monkeypatch, [plan])
    assert searched and searched[-1]["standalone_question"].endswith("counted by EP group (each position per EP group)")


def test_vote_tables_with_different_groupings_both_run(monkeypatch):
    """The plain vote table and the one by EP group are two tables, even when the router reads them alike."""
    plan = [step("s1", "votes", "ALL", file="Example file", part="final"),
            step("s2", "votes", "ALL", file="Example file", part="final", by="ep_group")]
    _, _, searched, _ = _run(monkeypatch, [plan])
    assert len(searched) == 2


def test_several_rows_of_a_table_are_one_group(monkeypatch):
    """"those five member states": sN.top:K is the MEPs of the table's first K rows."""
    tables = {"rank": {"target": "members", "metric": "count", "rows": [{"member_state": "A"}, {"member_state": "B"}, {"member_state": "C"}],
                       "totals": {"members": 6}}}
    plan = [step("s1", "table", "ALL", request="rank"), step("s2", "search", "s1.top:2", material="comments", request="x")]
    _, trace, searched, _ = _run(monkeypatch, [plan], reading={"rank": {"query_type": "count_rank", "topic_keywords": []}}, tables=tables,
                                 rows=[["m0"], ["m1", "m2"], ["m5"]])
    assert not trace["problems"] and sorted(searched[-1]["member_ids"]) == ["m0", "m1", "m2"]


def test_a_plan_with_no_step_for_an_ask_is_sent_back(monkeypatch):
    """Each ask of the first reading needs a step that can give its kind of material, before anything runs."""
    asks = [{"text": "Which of them met tobacco companies?", "capability": "material_search", "material": "evidence", "answerable": True},
            {"text": "How did they vote?", "capability": "votes_table", "material": "votes", "answerable": True}]
    bad = [step("s1", "votes", "ALL", file="Example file", part="final", ask=2)]
    good = bad + [step("s2", "search", "ALL", material="tobacco_evidence", request="meetings", ask=1)]
    _, trace, searched, asked = _run(monkeypatch, [bad, good], rt={"asks": asks})
    assert len(asked) == 2 and len(trace["problems"][0]) == 1 and "met tobacco companies" in trace["problems"][0][0]
    assert any(s["standalone_question"].startswith("Their tobacco evidence") for s in searched)


def test_the_user_sees_each_step_as_it_runs(monkeypatch):
    """The plan first, then each step running and done, with what it found (the stream's progress events)."""
    seen = []
    plan = [step("s1", "votes", "ALL", file="Example file", part="final"),
            step("s2", "search", "s1.against", material="comments", request="tobacco taxes")]
    _run(monkeypatch, [plan], progress=seen.append)
    assert seen[0]["kind"] == "plan" and [x["id"] for x in seen[0]["steps"]] == ["s1", "s2"]
    states = [(e["id"], e["state"]) for e in seen[1:]]
    assert states.index(("s1", "running")) < states.index(("s1", "done")) < states.index(("s2", "running")) < states.index(("s2", "done"))
    s1 = next(e for e in seen if e.get("id") == "s1" and e["state"] == "done")
    assert "6 against" in s1["result"] and "12 for" in s1["result"]
    s2 = next(e for e in seen if e.get("id") == "s2" and e["state"] == "done")
    assert "6 MEPs" in s2["text"] and s2["result"].endswith("for 6 MEPs")


def test_any_unique_step_name_works(monkeypatch):
    """A corrected plan may name its steps s3a, s4a …: any unique name without a dot is a step (a strict s1, s2 … rule dropped
    such steps and every step behind them, 4 Dec 2026)."""
    plan = [step("s3a", "votes", "ALL", file="Example file", part="final"),
            step("s3", "search", "s3a.against", material="comments", request="x")]
    _, trace, searched, _ = _run(monkeypatch, [plan])
    assert not trace["problems"] and len(searched) == 2



def test_the_first_reading_has_its_own_time_limit(monkeypatch):
    """A stuck first reading is cut at config.CALL_TIMEOUT_S["route"], with no retries hidden in the client (the router retries it
    once); other calls keep the client's settings (7 Dec 2026: one 50 s wait used up c-brief-02's whole time)."""
    import asyncio
    from app import config, llm
    seen = []

    class Fake:
        def __init__(self, timeout=None, max_retries=None):
            self.timeout, self.max_retries = timeout, max_retries
        def with_options(self, timeout=None, max_retries=None):
            return Fake(timeout, max_retries)
        chat = property(lambda self: self)
        completions = property(lambda self: self)
        async def create(self, **kw):
            seen.append((kw["response_format"]["json_schema"]["name"], self.timeout, self.max_retries))
            msg = type("M", (), {"content": '{"ok": true}'})
            return type("R", (), {"usage": None, "choices": [type("C", (), {"message": msg})]})
    monkeypatch.setattr(llm, "client", lambda: Fake())
    for name in ("route", "plan"):
        asyncio.run(llm.complete_json([{"role": "user", "content": "x"}], {"type": "object"}, name=name))
    assert seen == [("route", config.CALL_TIMEOUT_S["route"], 0), ("plan", None, None)]
    assert 0 < config.CALL_TIMEOUT_S["route"] < config.OPENAI_TIMEOUT


def _ask(text, cap, group_by=None, categories=()):
    return {"text": text, "material": "votes" if cap == "votes_table" else "facts", "capability": cap, "group_by": group_by,
            "categories": list(categories), "answerable": True}


def test_the_check_wants_each_asks_grouping_in_a_step():
    """c-p01 (4 Dec 2026): the asks "by EP group" and "by member state" ran as one votes step counted by position."""
    from app.skills.complex import skill as tools
    asks = [_ask("Which EP groups cast the most votes against", "votes_table", "ep_group"),
            _ask("Which member states cast the most votes against", "votes_table", "member_state")]
    vote = {"id": "s1", "tool": "votes", "within": "ALL", "file": "F", "part": "final"}
    probs = tools.check([{**vote, "by": []}], [], False, asks=asks)
    assert any("by EP group" in p for p in probs) and any("by member state" in p for p in probs)
    ok = [{**vote, "by": ["ep_group"]}, {**vote, "id": "s2", "by": ["member_state"]}]
    assert not [p for p in tools.check(ok, [], False, asks=asks) if "needs its counts" in p]


def test_the_check_refuses_one_merged_count_for_asks_of_different_categories():
    from app.skills.complex import skill as tools
    """c-long-02 (4 Dec 2026): industry ties, tobacco-control and met-only per EP group, counted as one number per group."""
    from app.skills.complex import skill as tools
    asks = [_ask("industry ties per group", "members_table", "ep_group", ["Industry ties · some", "Industry ties · strong"]),
            _ask("tobacco-control per group", "members_table", "ep_group", ["Tobacco-control · some", "Tobacco-control · strong"]),
            _ask("met only per group", "members_table", "ep_group", ["Met tobacco-industry representatives only"])]
    table = {"id": "s1", "tool": "table", "within": "ALL", "request": "count per EP group", "by": ["ep_group"]}
    assert any("merge them" in p for p in tools.check([table], [], False, asks=asks))
    split = {**table, "by": ["ep_group", "tobacco_category"]}
    assert not [p for p in tools.check([split], [], False, asks=asks) if "merge" in p]
    three = [{**table, "id": f"s{k}"} for k in (1, 2, 3)]   # one table per category set is fine too
    assert not [p for p in tools.check(three, [], False, asks=asks) if "merge" in p]


def test_a_steps_grouping_reaches_its_table_as_data():
    from app.skills.complex import run_request, skill as tools
    rt = {"table": {"target": "members", "metric": "count", "group_by": "ep_group"}}
    t = run_request.bind_by(rt, ["ep_group", "tobacco_category"])["table"]
    assert (t["group_by"], t["then_by"]) == ("ep_group", ["tobacco_seat"])
    assert run_request.bind_by({"table": None}, ["ep_group"])["table"] is None
    assert tools.by_of({"by": "ep_group"}) == ["ep_group"] and tools.by_of({"by": ["x", "party"]}) == ["party"]


def test_the_readings_grouping_list_becomes_the_first_and_the_rest():
    from app.route.shape import table_from_route
    t = table_from_route({"target": "members", "metric": "count", "group_by": ["ep_group", "tobacco_seat"], "rank_by": None, "direction": None})
    assert (t["group_by"], t["then_by"]) == ("ep_group", ["tobacco_seat"])
    assert table_from_route({"group_by": []})["group_by"] is None
    assert table_from_route({"group_by": "party"})["group_by"] == "party"   # an old single value


def test_an_empty_find_step_is_an_alias_never_a_reason_to_drop_the_plan(monkeypatch):
    """c-paste-03 (8 Dec 2026): a correction put "find everyone" (no condition) in front of the votes step; it was dropped as empty and
    every step after it went too. Now it means the group it works within, and the plan runs."""
    plan = [step("s1", "find_members", "ALL"), step("s2", "votes", "s1", file="Example file", part="final", by=["member_state"]),
            step("s3", "search", "s2.against", material="comments", request="x")]
    _, trace, searched, asked = _run(monkeypatch, [plan])
    assert len(asked) == 1 and not trace["problems"] and trace["repaired"] == ["s1: a find_members step with no condition, so s1 means ALL"]
    assert [s["id"] for s in trace["steps"]] and "s1" not in [s["id"] for s in trace["steps"]]
    assert sorted(searched[-1]["member_ids"]) == sorted(f"m{i}" for i in range(0, 18, 3))
    from app.skills.complex import skill as tools
    kept, _ = tools.repair(plan, alias_empty=False)
    assert kept[0]["id"] == "s1", "with a group from the conversation the check still sends it back (work within that group)"


def test_searched_for_tobacco_ties_comes_from_the_members_table(monkeypatch):
    """The in-memory members don't carry tobacco_searched: read from the table (8 Dec 2026: c-long-01 found 0 of 373)."""
    plan = [step("s1", "find_members", "ALL", tobacco_searched=True), step("s2", "search", "s1", material="comments", request="x")]
    _, trace, searched, _ = _run(monkeypatch, [plan])
    assert trace["steps"][0]["out"]["size"] == 12 and len(searched[-1]["member_ids"]) == 12



def test_every_grouping_the_reading_can_ask_for_can_be_planned():
    """One list (9 Dec 2026): the planner's breakdowns are the reading's. Kept by hand, the planner's list twice lacked one the reading
    used (tobacco_category, then member: "how each voted" could only be counted by position), and the check skipped it."""
    from app import router
    from app.skills.complex import skill as tools
    from app.route import asks
    for g in list(router.GROUP_BY) + list(asks.GROUPINGS):
        assert tools.PLAN_KEY.get(g, g) in tools.BY_WORDS, g
    assert set(tools.plan_schema(_store())["properties"]["steps"]["items"]["properties"]["by"]["items"]["enum"]) == set(tools.BY_WORDS)
    assert set(tools.TABLE_KEY.values()) <= set(router.GROUP_BY)


def test_how_each_voted_is_sent_back_and_never_dropped(monkeypatch):
    """c-p02 (9 Dec 2026): "how each voted" planned as one votes step counted by position. The check sends it back; if the
    correction still lacks it, code adds the grouping to the votes step (never lost after the one correction)."""
    asks = [_ask("How did each of them vote on the final text?", "votes_table", "member")]
    plan = [step("s1", "find_members", "ALL", member_state=["Exampleland"]),
            step("s2", "votes", "s1", file="Example file", part="final", by=[])]
    _, trace, searched, asked = _run(monkeypatch, [plan, plan], rt={"asks": asks})
    assert len(asked) == 2 and any("by MEP" in p for p in trace["problems"][0])
    assert any("member added to `by`" in r for r in trace["repaired"]) and not trace["not_covered"]
    assert searched[-1]["standalone_question"].endswith("counted by MEP (each position per MEP)")


def test_a_list_already_counts_per_member():
    """A members table's rows are its MEPs: "list the MEPs with strong ties" (an ask counted per member) needs no `by` [member]."""
    from app.skills.complex import skill as tools
    asks = [_ask("List the MEPs with strong ties", "members_table", "member")]
    assert not tools.missing_by(asks[0], [{"id": "s1", "tool": "table", "within": "ALL", "request": "list them", "by": []}])
    assert tools.missing_by(_ask("how each voted", "votes_table", "member"), [{"id": "s1", "tool": "table", "by": []}]) == "member"


def test_a_breakdown_code_cannot_place_is_said_not_lost():
    """Several table steps: which one an ask means is the planner's call, so code doesn't guess; the ask is returned for the answer
    to say it couldn't break it down."""
    from app.skills.complex import skill as tools
    tables = [{"id": f"s{k}", "tool": "table", "within": "ALL", "request": f"t{k}", "by": []} for k in (1, 2)]
    plan, said, left = tools.add_groupings(tables, [_ask("ties per member state", "members_table", "member_state")])
    assert plan == tables and not said and left and "member state" in left[0]
    one, said, left = tools.add_groupings(tables[:1], [_ask("ties per member state", "members_table", "member_state")])
    assert one[0]["by"] == ["member_state"] and said and not left


def test_an_ask_with_two_groupings_needs_both():
    """c-p02 (9 Dec 2026): "for each country, how each MEP voted" is two groupings. Read as one (member state), a plan with
    no per-MEP breakdown passed the check; with the list, both are checked, and code adds what the correction still lacks."""
    from app.skills.complex import skill as tools
    from app.route import asks
    a = asks.checked({"text": "For each country, how did each MEP vote?", "material": "votes", "capability": "votes_table",
                      "group_by": ["member_state", "member"], "answerable": True}, 0, "q")
    assert (a["group_by"], a["then_by"], a["cannot_by"]) == ("member_state", ["member"], [])
    vote = {"id": "s1", "tool": "votes", "within": "ALL", "file": "F", "part": "final"}
    assert tools.missing_by(a, [{**vote, "by": ["member_state"]}]) == "member"
    assert tools.missing_by(a, [{**vote, "by": ["member_state", "member"]}]) is None
    plan, said, left = tools.add_groupings([{**vote, "by": []}], [a])
    assert plan[0]["by"] == ["member_state", "member"] and len(said) == 2 and not left
    _, _, left = tools.add_groupings([{"id": "t1", "tool": "table", "by": []}, {"id": "t2", "tool": "table", "by": []}],
                                     [{**a, "capability": "members_table", "material": "facts"}])
    assert len(left) == 1, "a grouping code can't place is said once, and the loop ends"


def test_a_later_grouping_maia_cannot_split_by_is_said_not_refused():
    from app.route import asks
    a = asks.checked({"text": "votes per group and platform", "material": "votes", "capability": "votes_table",
                      "group_by": ["ep_group", "platform"], "answerable": True}, 0, "q")
    assert a["answerable"] and a["group_by"] == "ep_group" and a["then_by"] == [] and a["cannot_by"] == ["platform"]
    old = asks.checked({"text": "x", "material": "votes", "capability": "votes_table", "group_by": "party", "answerable": True}, 0, "q")
    assert (old["group_by"], old["then_by"]) == ("party", []), "a reading recorded before (one value) still reads"


def _cond_ask(text, cap, material, **kw):
    return {"text": text, "capability": cap, "material": material, "group_by": None, "then_by": [], "categories": [],
            "answerable": True, "date_from": None, "date_to": None, "platform": [], "sentiment": [], **kw}


def test_each_step_names_the_ask_it_serves():
    """Every votes, table or search step serves one ask (9 Dec 2026), as data: a step without one is sent back once; after the
    correction it still runs (never dropped for a missing number). An ask is covered only by its own steps."""
    from app.skills.complex import skill as tools
    asks = [_cond_ask("How did they vote?", "votes_table", "votes"), _cond_ask("What do commenters say?", "material_search", "comments")]
    vote = {"id": "s1", "tool": "votes", "within": "ALL", "file": "F", "part": "final", "by": []}
    search = {"id": "s2", "tool": "search", "within": "ALL", "material": "comments", "request": "x"}
    probs = tools.check([vote, search], [], False, asks=asks)
    assert sum("name the ask it serves" in p for p in probs) == 2
    assert not tools.check([{**vote, "ask": 1}, {**search, "ask": 2}], [], False, asks=asks)
    assert not tools.check([vote, search], [], False, allow_all=True, asks=asks), "after the correction: runs, never dropped"
    wrong = tools.check([{**vote, "ask": 1}, {**search, "ask": 1}], [], False, asks=asks)
    assert any(p.startswith("ask 2") for p in wrong), "the comment search labelled for the votes ask leaves ask 2 unserved"




def test_vote_groups_keep_to_the_asks_period():
    """The groups a votes step hands on follow its ask's period, as its table does (the same SQL condition)."""
    from app.skills.complex import skill as tools, votes
    st, seen = _store(), []
    inner = st.q
    st.q = lambda sql, params=None: (seen.append((sql, params)), inner(sql, params))[1]
    votes.vote_groups(tools.Groups(st), st, "ALL", "Example file", "final", ("2026-01-01", "2026-12-31"))
    sql, params = seen[-1]
    assert "date >= ?" in sql and "date <= ?" in sql and params[-2:] == ["2026-01-01", "2026-12-31"]
    votes.vote_groups(tools.Groups(st), st, "ALL", "Example file", "final")
    assert "date >=" not in seen[-1][0], "no period: every vote, as before"


def test_an_asks_period_stays_on_its_own_steps(monkeypatch):
    """The live question (9 Dec 2026): "voted for tobacco this year … and the most commented-on MEPs". The question's period and
    platform are found by the first reading; which asks they belong to is data (one small call, choosing from the question's own);
    the planner wrote "in 2026" into every request, and the steps keep their ask's conditions, whatever their words were read as.
    The answer is told each part's ask, never the planner's words."""
    asks = [_cond_ask("Who voted for it this year?", "votes_table", "votes"),
            _cond_ask("What do commenters on X say about them?", "material_search", "comments"),
            _cond_ask("Who is most commented on?", "members_table", "facts")]
    rt = {"asks": asks, "date_from": "2026-01-01", "date_to": "2026-12-31", "platform": ["X"]}
    in_2026 = {"date_from": "2026-01-01", "date_to": "2026-12-31", "platform": ["X"]}
    plan = [step("s1", "votes", "ALL", file="Example file", part="final", ask=1),
            step("s2", "search", "s1.for", material="comments", request="on X in 2026", ask=2),
            step("s3", "table", "ALL", request="most commented on in 2026", ask=3)]
    said = {"asks": [{"ask": 1, "period": True, "platform": []}, {"ask": 2, "period": False, "platform": ["X"]},
                     {"ask": 3, "period": False, "platform": []}]}
    results, trace, searched, _ = _run(monkeypatch, [plan], rt=rt, conditions=said,
                                       reading={"on X in 2026": in_2026, "most commented on in 2026": in_2026})
    by_q = {b["standalone_question"].split(":")[-1].strip(): b for b in searched}
    assert not trace["problems"]
    assert (by_q["on X in 2026"]["date_from"], by_q["on X in 2026"]["platform"]) == (None, ["X"])
    assert (by_q["most commented on in 2026"]["date_from"], by_q["most commented on in 2026"]["platform"]) == (None, [])
    votes = next(b for q, b in by_q.items() if q.startswith("How they voted"))
    assert (votes["date_from"], votes["date_to"]) == ("2026-01-01", "2026-12-31")
    heads = [r["part"]["question"] for r in results]
    assert any(h.startswith("Who is most commented on?") for h in heads) and not any("in 2026" in h for h in heads)


def test_a_tables_kind_of_material_is_its_asks(monkeypatch):
    """The live question (9 Dec 2026): the planner wrote "rank MEPs by comments on their own X posts"; read as own posts only, a
    filter a comment-count table can't apply, the ranking was refused. A table's kind of material comes from its ask (the
    question's own, assigned like a period), never from the step's words; a search keeps its step's reading, as before."""
    asks = [_cond_ask("What do they post about?", "material_search", "own_posts"),
            _cond_ask("Who is most commented on?", "members_table", "facts")]
    own = {"point_type": ["own_posts"]}
    plan = [step("s1", "search", "ALL", material="own_posts", request="their own posts", ask=1),
            step("s2", "table", "ALL", request="ranked by comments on their own posts", ask=2)]
    _, trace, searched, _ = _run(monkeypatch, [plan], rt={"asks": asks}, reading={"their own posts": own,
                                                                                  "ranked by comments on their own posts": own})
    by_q = {b["standalone_question"].split(":")[-1].strip(): b for b in searched}
    assert not trace["problems"]
    assert by_q["ranked by comments on their own posts"]["point_type"] == []
    assert by_q["their own posts"]["point_type"] == ["own_posts"]
    plan = [step("s0", "find_members", "ALL", member_state=["Exampleland"]), step("s1", "table", "ALL", request="speeches counted", ask=1),
            step("s2", "table", "s0", request="comments counted", ask=2)]
    said = {"asks": [{"ask": 1, "point_type": ["plenary"]}, {"ask": 2, "point_type": []}]}
    tables = [_cond_ask("Who speaks most in plenary?", "members_table", "facts"), asks[1]]
    _, _, searched, _ = _run(monkeypatch, [plan], rt={"asks": tables, "point_type": ["plenary"]}, conditions=said,
                             reading={"comments counted": own})
    by_q = {b["standalone_question"].split(":")[-1].strip(): b for b in searched}
    assert by_q["speeches counted"]["point_type"] == ["plenary"] and by_q["comments counted"]["point_type"] == []


def test_the_questions_conditions_are_assigned_never_invented():
    """No condition in the question: no call, nothing put on the steps. One ask: it takes them all. A failed call: every ask takes
    them all (the question's reading). The call can only choose among the question's own conditions."""
    import asyncio as aio
    from app import llm
    from app.skills.complex import skill as tools
    asks = [_cond_ask("a", "votes_table", "votes"), _cond_ask("b", "material_search", "comments")]
    calls = []

    async def fake(messages, schema, name="route", model=None, effort=None):
        calls.append(schema)
        if name == "fail":
            raise RuntimeError
        return {"asks": [{"ask": 2, "period": True, "platform": ["X", "Made-up"]}]}
    llm_complete = llm.complete_json
    try:
        llm.complete_json = fake
        assert aio.run(tools.ask_conditions("q", asks, {})) == {1: {}, 2: {}} and not calls
        # (ask 1 is a vote: a vote is on no platform, so it never takes one, asks.conditions_for)
        one = aio.run(tools.ask_conditions("q", asks[:1], {"date_from": "2026-01-01", "platform": ["X"]}))
        assert one == {1: {"date_from": "2026-01-01", "date_to": None}} and not calls
        got = aio.run(tools.ask_conditions("q", asks, {"date_from": "2026-01-01", "date_to": "2026-12-31", "platform": ["X"]}))
        assert got[2] == {"date_from": "2026-01-01", "date_to": "2026-12-31", "platform": ["X"]}
        assert got[1] == {"date_from": "2026-01-01", "date_to": "2026-12-31"}, "an ask the call left out keeps all it can take"
        enum = calls[-1]["properties"]["asks"]["items"]["properties"]["platform"]["items"]["enum"]
        assert enum == ["X"], "only the question's own platforms can be chosen"

        async def failing(*a, **kw):
            raise RuntimeError
        llm.complete_json = failing
        assert aio.run(tools.ask_conditions("q", asks, {"platform": ["X"]})) == {1: {}, 2: {"platform": ["X"]}}
    finally:
        llm.complete_json = llm_complete


def test_an_ask_takes_only_the_conditions_its_material_can():
    """The Italy brief (15 Dec 2026, live): read as "only tobacco evidence", the call gave the votes ask "plenary speeches" and the
    own-posts ask "tobacco evidence"; the vote table kept the 4 MEPs who spoke, no post was left, and the answer said the votes
    "cover only four" MEPs. Whatever the call hands out, an ask keeps only what its material is made of (asks.KINDS), a vote and
    the public record are on no platform, and a comment stance narrows comments (and counts) only. A kind left with none is removed,
    so the ask's steps keep their own reading of their material."""
    import asyncio as aio
    from app import llm
    from app.skills.complex import skill as tools
    asks = [_cond_ask("What is going on?", "material_search", "evidence"), _cond_ask("How did they vote?", "votes_table", "votes"),
            _cond_ask("What do they post?", "material_search", "own_posts"), _cond_ask("What do commenters say?", "material_search", "comments"),
            _cond_ask("Who is most criticised?", "members_table", "facts")]
    everything = {"point_type": ["evidence", "plenary", "own_posts", "criticised"], "platform": ["X"], "sentiment": ["critical"]}

    async def fake(messages, schema, name="route", model=None, effort=None):
        return {"asks": [{"ask": k, **everything} for k in range(1, 6)]}   # (every condition to every ask: the worst case)
    async def failing(*a, **kw):
        raise RuntimeError
    llm_complete = llm.complete_json
    try:
        llm.complete_json = fake
        got = aio.run(tools.ask_conditions("q", asks, everything))
        llm.complete_json = failing   # (a failed call: every ask takes all the question's conditions it can)
        only_evidence = aio.run(tools.ask_conditions("q", asks[1:3], {"point_type": ["evidence"]}))
    finally:
        llm.complete_json = llm_complete
    assert got[1] == {"point_type": ["evidence", "plenary"]}, "the public record: its kinds, no platform, no stance"
    assert got[2] == {}, "a vote takes no kind, platform or stance: its table covers the whole group"
    assert got[3] == {"point_type": ["own_posts"], "platform": ["X"]}, "own posts: on a platform, no commenters' stance"
    assert got[4] == {"point_type": ["criticised"], "platform": ["X"], "sentiment": ["critical"]}
    assert got[5] == everything, "a count can be of any kind"
    assert only_evidence == {1: {}, 2: {}}, "a kind an ask's material doesn't have is removed, not emptied"


def test_a_votes_step_outside_its_asks_period_is_sent_back():
    """The live question (9 Dec 2026): "voted for tobacco this year" planned on the smoke-free vote of 28 Nov 2024. The file's vote
    dates are data: a votes step whose file was voted outside its ask's period goes back once, naming the files voted in it."""
    from app.skills.complex import skill as tools
    asks = [_cond_ask("Who voted for it this year?", "votes_table", "votes")]
    conds = {1: {"date_from": "2026-01-01", "date_to": "2026-12-31"}}
    dates = {"Smoke-free": ("2024-11-28", "2024-11-28"), "Excise": ("2026-06-17", "2026-06-17")}
    vote = {"id": "s1", "tool": "votes", "within": "ALL", "part": "final", "by": [], "ask": 1}
    probs = tools.check([{**vote, "file": "Smoke-free"}], [], False, asks=asks, vote_dates=dates, conds=conds)
    assert any("was voted 2024-11-28, outside ask 1's period" in p and "the files voted in it are Excise" in p for p in probs)
    assert not tools.check([{**vote, "file": "Excise"}], [], False, asks=asks, vote_dates=dates, conds=conds)
    assert not tools.check([{**vote, "file": "Smoke-free"}], [], False, asks=asks, vote_dates=dates, conds={1: {}})


def test_a_vote_that_picks_out_who_takes_no_period(monkeypatch):
    """c-time-02 (all three v1.0.9 runs, 21-22 Dec 2026): "since September, what have commenters said on the pages of MEPs who voted
    against the recast, and is it different for those who voted for it?". Both asks are about comments: the votes steps serving
    them only pick out who. The period dated the vote of 17 June, both sides had 0 MEPs and nothing was searched. The period
    stays on the comment searches; the vote's groups, its table and its check take none (asks.vote_step_conditions). An ask
    about the votes still dates them (test_a_votes_step_outside_its_asks_period_is_sent_back)."""
    from app.skills.complex import skill as tools, votes
    asks = [_cond_ask("What did commenters say on the pages of those who voted against?", "material_search", "comments"),
            _cond_ask("Is it different on the pages of those who voted for it?", "material_search", "comments")]
    since = {"date_from": "2026-09-01", "date_to": None}
    rt = {"asks": asks, **since}
    plan = [step("s1", "votes", "ALL", file="Example file", part="final", ask=1),
            step("s2", "search", "s1.against", material="comments", request="tobacco taxes", ask=1),
            step("s3", "search", "s1.for", material="comments", request="tobacco taxes, compared", ask=2)]
    said = {"asks": [{"ask": 1, "period": True}, {"ask": 2, "period": True}]}
    periods, real = [], votes.vote_groups
    monkeypatch.setattr(votes, "vote_groups", lambda *a: (periods.append(a[5]), real(*a))[1])
    _, trace, searched, _ = _run(monkeypatch, [plan], rt=rt, conditions=said)
    assert not trace["problems"]
    assert periods == [(None, None)], "the vote picks out who: every vote on the file"
    by_q = {b["standalone_question"].split(":")[-1].strip(): b for b in searched}
    vote_table = next(b for q, b in by_q.items() if q.startswith("How they voted"))
    assert (vote_table["date_from"], vote_table["date_to"]) == (None, None)
    for q in ("tobacco taxes", "tobacco taxes, compared"):
        assert by_q[q]["date_from"] == "2026-09-01", "the period stays on the comments"
    assert len(by_q["tobacco taxes"]["member_ids"]) == 6 and len(by_q["tobacco taxes, compared"]["member_ids"]) == 12
    # the check: a vote voted before the comments' period is not sent back when it only picks out who
    dates = {"Example file": ("2026-06-17", "2026-06-17")}
    assert not tools.check(plan, [], False, asks=asks, vote_dates=dates, conds={1: since, 2: since})


def test_a_step_takes_only_the_conditions_its_own_material_can(monkeypatch):
    """The Italy brief after the ask rule (16 Dec 2026, ik-02 / ik-08): "what they say" (what the MEPs themselves said: posts and
    the public record) takes "tobacco evidence", and its own-posts search ran as evidence only: it found the evidence again, no
    post. Each step is checked by its own material too: the own-posts search keeps its own reading; a vote table takes no kind."""
    asks = [_cond_ask("What do they say?", "material_search", "own_words"), _cond_ask("How did they vote?", "votes_table", "votes")]
    plan = [step("s1", "search", "ALL", material="own_posts", request="their posts", ask=1),
            step("s2", "search", "ALL", material="tobacco_evidence", request="their record", ask=1),
            step("s3", "votes", "ALL", file="Example file", part="final", ask=2)]
    said = {"asks": [{"ask": 1, "point_type": ["evidence"]}, {"ask": 2, "point_type": ["evidence"]}]}
    _, trace, searched, _ = _run(monkeypatch, [plan], rt={"asks": asks, "point_type": ["evidence"]}, conditions=said,
                                 reading={"their posts": {"point_type": ["own_posts"]}})
    assert not trace["problems"]
    by_q = {b["standalone_question"].split(":")[-1].strip(): b for b in searched}
    assert by_q["their posts"]["point_type"] == ["own_posts"], "an own-posts search never runs as evidence only"
    assert by_q["their record"]["point_type"] == ["evidence"], "the evidence search keeps the question's kind"
    vote = next(b for b in searched if b["standalone_question"].startswith("How they voted"))
    assert vote["point_type"] == [], "a vote table covers its whole group, whatever kind the ask was handed"


def test_a_sql_step_searching_by_meaning_is_read_and_run(monkeypatch):
    """The sql tool's `meaning` is a list of objects (21 Dec 2026): the plan is read as it is (reading the enums' wire names only
    touches strings; a dict there stopped complex mode, c-time-02 / post-13 / post-17) and the step runs on the panel's filters."""
    from app.skills import sql_rows
    got = {}

    async def run_query(store, query, meaning, f=None, member_ids=None):
        got.update(query=query, meaning=meaning, member_ids=member_ids)
        return {"table": {"rows": [{"n": 1}], "columns": ["n"], "target": "rows"}, "passages": [], "coverage_note": ""}, \
            {"rows": 1, "total": 1, "ms": 1, "scoped": [], "meaning": []}
    monkeypatch.setattr(sql_rows, "run_query", run_query)
    near = {"phrase": "fuel prices", "of": "comments", "member_ids": None, "platform": None, "post_id": None, "closest": None}
    plan = [step("s1", "sql", "ALL", ask=1, query="SELECT count(*) AS n FROM near_m1", meaning=[near])]
    results, trace, _, _ = _run(monkeypatch, [plan])
    assert got["meaning"] == [near] and got["query"] == "SELECT count(*) AS n FROM near_m1"
    assert [r["tool"] for r in results] == ["sql"] and not trace["problems"]


def test_the_question_log_keeps_what_the_router_read():
    """23 Dec 2026, the pod: "let's do <name>" after "posts with more than 300 comments" ran a query without the condition, and the
    log held only the words typed: whether the router or the planner lost it couldn't be told. The log keeps the router's reading
    (the question rewritten, its asks, its conditions) and each plan; the reading is an admin's, never a viewer's."""
    from types import SimpleNamespace as NS
    from app import main
    from app.skills.base import reading_record
    rt = {"standalone_question": "Show Example MEMBER1's posts with more than 300 comments, newest first", "member_ids": ["m1"],
          "date_from": None, "platform": [],
          "asks": [{"text": "her posts with more than 300 comments", "material": "own_posts", "capability": "rows",
                    "who_from": "conversation", "uses_previous": True, "answerable": True, "group_by": []}]}
    got = reading_record(rt)
    assert got["standalone_question"] == rt["standalone_question"] and got["member_ids"] == ["m1"]
    assert got["asks"] == [{"text": "her posts with more than 300 comments", "material": "own_posts", "capability": "rows",
                            "who_from": "conversation", "uses_previous": True, "answerable": True}]
    assert "date_from" not in got and "platform" not in got, "only the conditions it found"
    plans = [[{"id": "s1", "tool": "sql", "query": "SELECT 1"}]]
    rec = main._question_record(NS(headers={}), NS(question="let's do her", sources="auto", filters=main.Filters()),
                                {"reading": got, "plan_checks": {"plans": plans}}, "an answer", "answered")
    assert rec["trace"]["reading"] == got and rec["trace"]["plan"]["plans"] == plans
    assert "reading" in main.AI_READING


def test_the_planner_is_told_who_the_conversations_group_is(monkeypatch):
    """23 Dec 2026, the pod: "let's do <name>" after a question about one MEP's posts. The planner read the conversation's group as
    "the MEPs this conversation is about (1 MEPs)", no name: it rebuilt her by her party (2 MEPs) in one run and dropped the
    question's condition in another. Every group it is handed is named, member by member, up to NAMED_MAX (the panel's too)."""
    from app.skills import sql_rows
    from app.skills.complex import skill as tools
    store = _store()
    asked = []

    async def complete_json(messages, schema, name="route", model=None, effort=None):
        asked.append(messages)
        return {"steps": []}
    from app import llm
    monkeypatch.setattr(llm, "complete_json", complete_json)
    body = SimpleNamespace(known_names={}, filters=SimpleNamespace(member_id=[]))
    asyncio.run(tools.run_plan("Her posts with more than 300 comments", {"asks": []}, [], store, None, time.perf_counter(),
                               [("CHAT", ["m1"], "the MEPs this conversation is about")], body))
    intro = asked[0][1]["content"]
    assert "CHAT = the MEPs this conversation is about (1 MEPs): Example MEMBER1 (member_id m1)" in intro
    many = [f"m{i}" for i in range(sql_rows.NAMED_MAX + 1)]
    store.by_id.update({i: {"name_en": f"Example MEMBER{i}"} for i in many})
    assert sql_rows.members_text(store, many) is None and sql_rows.members_text(store, many[:2]).count("member_id") == 2
