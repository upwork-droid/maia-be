"""Facts handed between parts, through the router's actual messages; no database or model calls."""
import asyncio
from collections import Counter
import json
import time
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("group_by", ["member_state", "ep_group", "party"])
@pytest.mark.parametrize("intervening", [0, 4])
def test_table_facts_reach_later_parts(monkeypatch, group_by, intervening):
    from app import llm, memory, parts, router

    attr = {"member_state": "member_state_name"}.get(group_by, group_by)
    members = [{"member_id": f"example-{i}", "name_en": f"Example Member {i}", "group": f"Example group {i}", attr: f"Example group {i}"}
               for i in range(32)]
    store = SimpleNamespace(members=members, by_id={m["member_id"]: m for m in members},
                            enums={k: [] for k in ("party", "ep_group", "member_state", "tobacco_seat")},
                            find_in_text=lambda q: [], q=lambda *a, **kw: [{"member_id": m["member_id"]} for m in members])
    rows = [{group_by: group, "n": n} for group, n in Counter(m["group"] for m in members).items()]
    table = {"target": "members", "metric": "count", "description": f"members grouped by {group_by}",
             "columns": [group_by, "n"], "rows": rows, "totals": {"members": len(members)},
             "shown": len(rows), "total_rows": len(rows), "partial": False, "sql": "not needed by the router"}
    filters = {"tobacco_searched": True}
    result = {"query_type": "count_rank", "no_members": False, "passages": [], "comments": [], "members": [],
              "stakeholders": [{"member": m["name_en"], "member_id": m["member_id"]} for m in members[:2]],
              "scope_obj": SimpleNamespace(ids=set(store.by_id)), "filters_used": filters, "table": table}
    questions = ["Which group has the most searched members?"] + [f"Background question {i}" for i in range(intervening)]
    followup = "How did members from that group vote?"
    pieces = [{"question": q, "uses_previous": False} for q in questions]
    pieces.append({"question": followup, "uses_previous": True})
    original = "Background for this briefing. " * 20 + " ".join(questions + [followup])
    seen = []
    schemas = []

    async def complete(messages, schema, **kwargs):
        seen.extend(messages)
        schemas.append(schema)
        return router.empty_route(followup)

    async def search(question, history, known, pending, focus):
        if question == followup:
            await router.llm_route(question, history, store)
        return router.empty_route(question), result

    monkeypatch.setattr(llm, "complete_json", complete)
    done = asyncio.run(parts.run(pieces, [], store, search, time.perf_counter(), question=original))
    assert not any(d["skipped"] for d in done)
    first = parts._previous_answer(done[0], store)
    assert len(first) > 1500   # exercises the router's former answer truncation
    mem = memory.parse(first)
    assert mem["table"] == {k: v for k, v in table.items() if k != "sql"}
    assert mem["about"]["filters"] == filters
    assert mem["listed"] == [m["name_en"] for m in members]
    payload = next(json.loads(m["content"].split("\n", 1)[1]) for m in seen if m["content"].startswith("This is one part"))
    row_choices = [c for c in payload["population_choices"] if c["ref"].startswith("part:1:row:") and not c["ref"].endswith(":group")]
    assert [c["label"] for c in row_choices] == rows
    assert payload["current_part"]["original_question"] == original
    assert all("ids" not in c for c in payload["population_choices"])
    assert "platform" not in schemas[-1]["properties"]
    assert "platform" in schemas[-1]["properties"]["material_request"]["properties"]
    assert schemas[-1]["properties"]["population_ref"]["type"] == "string"


def test_empty_and_partial_tables_keep_their_coverage():
    from app import memory, parts

    store = SimpleNamespace(members=[], by_id={})
    for rows, partial in (([], False), ([{"member_state": "Example state", "n": 0}], True)):
        table = {"rows": rows, "partial": partial, "description": "members grouped by member_state"}
        result = {"part": {"question": "Which member state has the most?"}, "rt": {}, "fixed": None,
                  "res": {"table": table}}
        assert memory.parse(parts._previous_answer(result, store))["table"] == table
