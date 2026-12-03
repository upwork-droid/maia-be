"""Population references bind factual result sets, independent of copied model filters."""
from types import SimpleNamespace


def _store():
    members = [{"member_id": "a", "name_en": "Example Alpha", "member_state_name": "State A", "tobacco_seat": "eligible"},
               {"member_id": "b", "name_en": "Example Beta", "member_state_name": "State A", "tobacco_seat": "other"},
               {"member_id": "c", "name_en": "Example Gamma", "member_state_name": "State B", "tobacco_seat": "eligible"}]
    return SimpleNamespace(members=members, by_id={m["member_id"]: m for m in members},
                           q=lambda *a, **kw: [{"member_id": m["member_id"]} for m in members])


def test_group_row_keeps_the_tables_original_eligibility():
    from app import populations

    store = _store()
    eligible = [m["member_id"] for m in store.members if m["tobacco_seat"] == "eligible"]
    result = {"part": {"question": "Which state leads among eligible members?"}, "rt": {},
              "res": {"scope_obj": SimpleNamespace(ids=eligible),
                      "table": {"target": "members", "rows": [{"member_state": "State A", "n": sum(store.by_id[mid]["member_state_name"] == "State A" for mid in eligible)}]}}}
    choices = {c["ref"]: c for c in populations.options(result, store, 1)}
    assert choices["part:1:row:1"]["ids"] == [m["member_id"] for m in store.members
                                              if m["tobacco_seat"] == "eligible" and m["member_state_name"] == "State A"]
    assert "b" not in choices["part:1:row:1"]["ids"]
    assert choices["part:1"]["ids"] == choices["part:1:row:1"]["ids"]
    assert choices["part:1:scope"]["ids"] == eligible
    assert choices["part:1:row:1:group"]["ids"] == [m["member_id"] for m in store.members if m["member_state_name"] == "State A"]


def test_empty_attribute_result_does_not_replace_the_continuing_population():
    from app import populations

    store = _store()
    base = list(store.by_id)
    result = {"part": {"question": "Do any of these members have another classification?"},
              "rt": {"population_ids": base}, "res": {"scope_obj": SimpleNamespace(ids=[]), "table": None}}
    choices = {c["ref"]: c for c in populations.options(result, store, 2)}
    assert choices["part:2"]["ids"] == base
    assert choices["part:2:matches"]["ids"] == []
    assert choices["part:2:found"]["ids"] == []


def test_invalid_and_empty_references_fail_closed():
    from app import memory, router
    from app.route import who

    history = [{"role": "assistant", "content": memory.text({"part_request": {"number": 2},
               "population_options": [{"ref": "part:1", "ids": [], "size": 0}]})}]
    for ref, invalid in (("part:1", False), ("part:999", True), (None, True)):
        out = {**router.empty_route("Which groups?"), "population_ref": ref, "population_protocol": True}
        reading = SimpleNamespace(history=history, out=out, store=_store(), written={}, ids=[])
        out.update(who.population(reading))
        assert out["population_ids"] == []
        assert bool(out["population_error"]) is invalid


def test_explicit_new_population_is_not_pinned_to_an_earlier_one():
    from app import memory, router
    from app.route import who

    out = {**router.empty_route("Do the same for another state"), "population_ref": "new",
           "member_ids": ["a"], "listed_ref": {"which": "all", "positions": []}, "focus_kept": True,
           "confirm": {"kind": "focus", "question": "Still about the earlier member?"}, "focus_members": ["a"]}
    history = [{"role": "assistant", "content": memory.text({"part_request": {"number": 2}})}]
    reading = SimpleNamespace(history=history, out=out, store=_store(), written={}, ids=[])
    out.update(who.population(reading))
    assert out["population_ids"] is None and out["population_error"] is None
    assert out["member_ids"] == [] and out["listed_ref"] is None and not out["focus_kept"]
    assert out["confirm"] is None and out["focus_members"] == []


def test_legitimate_platform_measure_is_preserved():
    from app import memory, router
    from app.route import material

    ask = {"material": "facts", "capability": "members_table"}
    history = [{"role": "assistant", "content": memory.text({"part_request": {"ask": ask}})}]
    out = {**router.empty_route("Average LinkedIn followers by group?"), "material_request": {"platform": ["LinkedIn"]},
           "table": {"metric": "count", "group_by": "ep_group", "rank_by": "followers"}}
    reading = SimpleNamespace(history=history, out=out, ask=ask, question="Average LinkedIn followers by group?")
    out.update(material.reading(reading))
    assert out["platform"] == ["LinkedIn"]


def test_legitimate_platform_row_count_is_preserved():
    from app import memory, router
    from app.route import material

    ask = {"material": "facts", "capability": "members_table"}
    history = [{"role": "assistant", "content": memory.text({"part_request": {"ask": ask}})}]
    out = {**router.empty_route("Count LinkedIn platform rows by group"), "material_request": {"platform": ["LinkedIn"]},
           "table": {"target": "member_platforms", "metric": "count", "group_by": "ep_group"}}
    reading = SimpleNamespace(history=history, out=out, ask=ask, question="Count LinkedIn platform rows by group")
    out.update(material.reading(reading))
    assert out["platform"] == ["LinkedIn"]


def test_reference_preserves_explicit_member_and_committee_narrowing():
    from app import memory, router
    from app.route import who

    history = [{"role": "assistant", "content": memory.text({"part_request": {"number": 2},
               "population_options": [{"ref": "part:1", "ids": ["a", "b"], "size": 2}]})}]
    for written, committee, described, expected in (({"Example Alpha": "a"}, [], [], ["a"]),
                                                    ({}, [{"name": "Example committee"}], ["a"], ["a"]),
                                                    ({}, [{"name": "Example committee"}], [], [])):
        out = {**router.empty_route("Which of those members?"), "population_ref": "part:1", "committees": committee}
        reading = SimpleNamespace(history=history, out=out, store=_store(), written=written, who_ids=described, ids=[])
        out.update(who.population(reading))
        assert out["population_ids"] == out["member_ids"] == expected
