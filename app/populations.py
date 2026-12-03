"""Exact populations available to a later question part; the router chooses a reference, code resolves its members."""
from . import memory

PROFILE_FIELDS = {"member_state": "member_state_name", "party": "party", "ep_group": "ep_group",
                  "gender": "gender", "tobacco_seat": "tobacco_seat"}


def _table_members(result, store, row=None):
    from .retriever import TARGETS
    from .scope import table_sql

    res, route = result["res"], result.get("rt") or {}
    target = (res.get("table") or {}).get("target")
    if target not in TARGETS:
        return None
    f = dict(res.get("filters_used") or {})
    spec = route.get("table") or {}
    if target == "votes":
        f.update(vote_files=spec.get("vote_files") or [], vote_part=spec.get("vote_part"), vote_position=spec.get("vote_position"))
    row = row or {}
    for key in PROFILE_FIELDS:
        if row.get(key) is not None:
            f[key] = [row[key]]
    if row.get("name_en") or row.get("member"):
        f["member_ids"] = [m["member_id"] for m in store.members if m["name_en"] == (row.get("name_en") or row.get("member"))]
    if target == "votes":
        if row.get("position"):
            f["vote_position"] = row["position"]
        if row.get("vote_file"):
            f["vote_files"] = [row["vote_file"]]
    if target == "evidence":
        for column, field in (("evidence_type", "evidence_types"), ("tobacco_side", "tobacco_side"), ("strength", "strength")):
            if row.get(column):
                f[field] = [row[column]]
    if target in ("themes", "member_platforms") and row.get("platform"):
        f["platform"] = [row["platform"]]
    if target == "themes" and row.get("sentiment"):
        f["sentiment"] = [row["sentiment"]]
    where, params, _ = table_sql(target, f)
    query = f"SELECT DISTINCT m.member_id FROM {TARGETS[target]['from']}" + (" WHERE " + " AND ".join(where) if where else "")
    ids = [r["member_id"] for r in store.q(query, params)]
    original = res.get("scope_obj")
    allowed = set(original.ids) if original is not None and original.ids is not None else None
    return [mid for mid in ids if allowed is None or mid in allowed]


def options(result, store, number):
    res, route = result["res"], result.get("rt") or {}
    scope = res.get("scope_obj")
    by_name = {m["name_en"]: m["member_id"] for m in store.members}
    found = [s.get("member_id") or by_name.get(s.get("member")) for s in res.get("stakeholders") or []]
    found = list(dict.fromkeys(mid for mid in found if mid in store.by_id))
    matched = list(scope.ids) if scope is not None and scope.ids is not None else list(store.by_id) if scope is not None else found
    searched = list(matched)
    table = res.get("table") or {}
    table_matches = _table_members(result, store) if table else None
    if table_matches is not None:
        matched = table_matches
    rows = table.get("rows") or []
    listed = [by_name.get(row.get("name_en") or row.get("member")) for row in rows]
    if listed and all(mid is not None for mid in listed):
        matched = list(dict.fromkeys(listed))
    base = route.get("population_ids")
    base = matched if base is None else list(base)
    if listed and all(mid is not None for mid in listed):
        base = matched
    prefix = f"part:{number}"
    out = [{"ref": prefix, "label": result["part"]["question"], "kind": "continuing population", "ids": base, "size": len(base)},
           {"ref": prefix + ":matches", "label": "Members matching this part's conditions", "kind": "matching population",
            "ids": matched, "size": len(matched)},
           {"ref": prefix + ":found", "label": "Members with material actually found", "kind": "found material",
            "ids": found, "size": len(found)},
           {"ref": prefix + ":scope", "label": "Entire search population before any ranking or returned-group selection",
            "kind": "search population", "ids": searched, "size": len(searched)}]
    if table and table.get("target") != "members" and table_matches is None and not any(listed):
        out = [choice for choice in out if choice["ref"] != prefix + ":matches"]
    represented = []
    grouped = table.get("target") == "members" and rows and not any(listed)
    for i, row in enumerate(rows, 1):
        filters = {PROFILE_FIELDS[k]: v for k, v in row.items() if k in PROFILE_FIELDS and v is not None}
        mid = by_name.get(row.get("name_en") or row.get("member"))
        record_group = table.get("target") in ("votes", "evidence", "themes", "member_platforms")
        if table.get("target") != "members" and not record_group and mid is None:
            grouped = False
            continue
        record_fields = {"votes": {"position", "vote_file"}, "evidence": {"evidence_type", "tobacco_side", "strength"},
                         "themes": {"platform", "sentiment"}, "member_platforms": {"platform"}}.get(table.get("target"), set())
        if record_group and mid is None and any(
                (isinstance(v, str) and k not in PROFILE_FIELDS and k not in record_fields)
                or (v is None and (k in PROFILE_FIELDS or k in record_fields)) for k, v in row.items()):
            grouped = False
            continue
        if not filters and mid is None and not record_group:
            grouped = False
            continue
        ids = _table_members(result, store, row) if record_group else [
            m for m in matched if (mid is None or m == mid) and all(store.by_id[m].get(k) == v for k, v in filters.items())]
        out.append({"ref": f"{prefix}:row:{i}", "label": row, "kind": "table row within this part's original scope",
                    "ids": ids, "size": len(ids)})
        if filters and mid is None:
            whole_group = [m["member_id"] for m in store.members if all(m.get(k) == v for k, v in filters.items())]
            if set(whole_group) != set(ids):
                out.append({"ref": f"{prefix}:row:{i}:group", "label": row,
                            "kind": "entire profile group, explicitly broader than the original eligibility/record selection",
                            "ids": whole_group, "size": len(whole_group)})
        represented.extend(ids)
    if grouped:
        selected = list(dict.fromkeys(represented))
        out[0] = {**out[0], "kind": "population represented by the returned table groups", "ids": selected, "size": len(selected)}
    return out


def context(history):
    request, choices = None, {}
    for turn in history or []:
        mem = memory.parse(turn.get("content")) if turn.get("role") == "assistant" else None
        if not mem:
            continue
        if isinstance(mem.get("part_request"), dict):
            request = mem["part_request"]
        for choice in mem.get("population_options") or []:
            if isinstance(choice, dict) and isinstance(choice.get("ref"), str) and isinstance(choice.get("ids"), list):
                choices[choice["ref"]] = choice
    return request, choices


def public_choices(choices):
    return [{k: v for k, v in choice.items() if k != "ids"} for choice in choices.values()]


def payload(request, choices):
    return {"current_part": request, "population_choices": public_choices(choices)}
