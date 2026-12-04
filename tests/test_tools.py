"""Plan, check, run (app/tools.py), with a stub planner, router and search: no database or model calls. Made-up members only.
Each test pins a rule of the design, so a later change can't quietly undo it: groups travel as data (step references), a request
narrows its group and never widens it, the plan is checked before anything runs (and sent back once with the reasons), ALL is
refused once when the question names a group, steps that mean the same run once, independent steps run together, and no step
starts after the time limit."""
import asyncio
import time
from types import SimpleNamespace

STATES = ["Exampleland", "Otherland", "Thirdland"]
EMPTY = {"member_state": [], "member_state_except": [], "ep_group": [], "ep_group_except": [], "party": [], "party_except": [],
         "gender": [], "tobacco_category": [], "tobacco_category_except": [], "committee": [], "tobacco_searched": None,
         "with_tobacco_evidence": None, "file": None, "part": None, "by": None, "material": None, "request": None}


def step(sid, tool, within, **kw):
    return {"id": sid, "tool": tool, "within": within, **EMPTY, **kw}


def _store():
    members = [{"member_id": f"m{i}", "name_en": f"Example MEMBER{i}", "member_state_name": STATES[i % 3], "ep_group": f"Group {i % 2}",
                "party": f"Party {i % 4}", "gender": "female" if i % 2 else "male",
                "tobacco_seat": "Industry ties · strong" if i < 6 else "Searched: unclear / no position", "tobacco_searched": i < 12}
               for i in range(18)]
    votes = [{"m": m["member_id"], "position": "against" if i % 3 == 0 else "for"} for i, m in enumerate(members)]

    def q(sql, params=None):
        if "AS f FROM votes" in sql:
            return [{"f": "Example file"}]
        if "FROM votes" in sql:
            return votes
        if "FROM committees" in sql:
            return [{"member_id": "m1"}, {"member_id": "m2"}]
        if "tobacco_evidence_items" in sql:
            return [{"member_id": f"m{i}"} for i in range(9)]
        return []
    return SimpleNamespace(members=members, by_id={m["member_id"]: m for m in members},
                           enums={"party": sorted({m["party"] for m in members}), "ep_group": ["Group 0", "Group 1"],
                                  "member_state": STATES, "gender": ["female", "male"],
                                  "tobacco_seat": sorted({m["tobacco_seat"] for m in members})},
                           committee_codes={"ENVI": "Environment"}, q=q)


def _run(monkeypatch, plans, rt=None, reading=None, t0=None, tables=None, rows=None):
    """Runs plan-check-run with the planner's plans scripted (the first, then the corrected one). -> (results, trace, searched routes,
    planner messages)."""
    from app import llm, populations, router, scope, tools
    store = _store()
    plans = list(plans)
    asked = []

    async def complete_json(messages, schema, name="route", model=None, effort=None):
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
    monkeypatch.setattr(tools, "fixed_reply", lambda rt_, res: None)
    monkeypatch.setattr(scope, "FINAL_VOTE_MARKS", ["example mark"])
    row_ids = rows or [["m0", "m3"]]
    monkeypatch.setattr(populations, "options", lambda result, store_, n: [{"ref": f"part:{n}:row:{i}", "ids": ids}
                                                                          for i, ids in enumerate(row_ids, 1)])
    body = SimpleNamespace(known_names={}, filters=SimpleNamespace(member_id=[]))
    results, trace = asyncio.run(tools.run("An example question", rt or {"asks": []}, [], store, search,
                                           time.perf_counter() if t0 is None else t0, [], body))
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


def test_who_conditions_belong_to_find_members(monkeypatch):
    """A plan that writes a condition on who on a table or search step (where it does nothing) is sent back."""
    bad = [step("s1", "find_members", "ALL", member_state=["Exampleland"]),
           step("s2", "search", "s1", material="comments", request="x", member_state_except=["Exampleland"])]
    good = [step("s1", "find_members", "ALL", member_state_except=["Exampleland"]), step("s2", "search", "s1", material="comments", request="x")]
    _, trace, searched, asked = _run(monkeypatch, [bad, good])
    assert len(asked) == 2 and "only a find_members step applies" in trace["problems"][0][0]
    assert len(searched) == 1 and len(searched[0]["member_ids"]) == 12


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
    _, trace, searched, asked = _run(monkeypatch, [bad, good])
    assert len(asked) == 2 and "no condition" in trace["problems"][0][0] and len(searched[0]["member_ids"]) == 6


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
    bad = [step("s1", "votes", "ALL", file="Example file", part="final")]
    good = bad + [step("s2", "search", "ALL", material="tobacco_evidence", request="meetings")]
    _, trace, searched, asked = _run(monkeypatch, [bad, good], rt={"asks": asks})
    assert len(asked) == 2 and len(trace["problems"][0]) == 1 and "met tobacco companies" in trace["problems"][0][0]
    assert any(s["standalone_question"].startswith("Their tobacco evidence") for s in searched)

