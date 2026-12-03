"""Opt-in population tracing observes routing without changing it or calling a model."""
import asyncio
import copy
from types import SimpleNamespace


def test_population_trace_keeps_each_checkpoint_without_changing_the_route(monkeypatch):
    from app import router

    question = "How did that group vote?"
    reading = router.empty_route(question)
    reading["member_state"] = ["Example state"]

    async def llm_route(*a, **kw):
        return copy.deepcopy(reading)

    def remember(r):
        r.listed = ["example-a"]
        return {"member_ids": r.listed}

    async def narrow(r):
        r.listed.append("example-b")
        return {"member_ids": list(r.listed), "table": {"target": "votes"}}

    monkeypatch.setattr(router, "llm_route", llm_route)
    monkeypatch.setattr(router, "STEPS", (remember, narrow))
    trace = {}
    store = SimpleNamespace()
    plain = asyncio.run(router.route(question, [], store))
    traced = asyncio.run(router.route(question, [], store, trace=trace))
    assert traced == plain == trace["final"]
    assert trace["reading"] == reading and trace["reading"]["member_ids"] == []
    first, second = trace["steps"]
    assert first["changed"]["listed_ids"] == {"before": [], "after": ["example-a"]}
    assert second["changed"]["listed_ids"] == {"before": ["example-a"], "after": ["example-a", "example-b"]}
    traced["member_ids"].append("later-change")
    assert trace["final"]["member_ids"] == ["example-a", "example-b"]


def test_retrieval_trace_preserves_table_refusal_before_fallback(monkeypatch):
    from app import main, retriever, router

    route = {**router.empty_route("Which groups?"), "query_type": "count_rank", "sql_mode": "table",
             "table": {"target": "members"}, "point_type": ["own_posts"]}
    base = {"scope_obj": SimpleNamespace(ids=["example-a"]), "filters_used": {"member_ids": ["example-a"]},
            "table": None, "timings": {}}

    async def retrieve(store, rt, *a, **kw):
        return copy.deepcopy({**base, **({"table_refused": ["point_type"]} if rt.get("table") else {"passages": [{}]})})

    monkeypatch.setattr(retriever, "retrieve", retrieve)
    body = SimpleNamespace(ignore=[], member_from=None)
    baseline = asyncio.run(main.search_with_fallback(None, route, {}, "auto", body))
    trace = {}
    observed = asyncio.run(main.search_with_fallback(None, route, {}, "auto", body, trace=trace))
    assert observed == baseline
    assert trace["initial"]["table_refused"] == ["point_type"]
    assert trace["fallback"]["route"]["query_type"] == "overview"
    assert trace["fallback"]["route"]["table"] is None
    assert trace["used"] == "fallback"
    assert trace["initial"]["member_ids"] == trace["fallback"]["result"]["member_ids"] == ["example-a"]


def test_gate_keeps_the_rejected_table_even_when_post_material_is_used():
    from app import scope

    s = SimpleNamespace(ids=["example-a"], sources=["facts", "posts"],
                        f={"platform": ["LinkedIn"]}, allows=lambda item: None)
    table = {"target": "members", "rows": [{"ep_group": "Example group"}], "not_applied": ["platform", "point_type"]}
    res = {"query_type": "count_rank", "table": table, "members": [], "comments": [],
           "passages": [{"id": "example-post", "md": {"platform": "LinkedIn", "point_type": "own_posts"}}]}
    assert scope.enforce(s, res) == []
    assert res["table"] is None and not res.get("table_refused")
    assert res["table_rejections"][0]["filters"] == ["platform", "point_type"]
    assert res["table_rejections"][0]["table"]["rows"] == table["rows"]
    table["rows"].clear()
    assert res["table_rejections"][0]["table"]["rows"]
