"""The router's word-rule budget (1 Dec 2026). The router had grown one word pattern per misread wording (69 by 1 Dec): each fix
caught its own wording, and fixes collided. KAI's router principle: the AI returns what the question means, code only checks
facts and limits. This test fails when the router has more word patterns than router_budget.json allows, and check_scope.sh
runs it, so a deploy refuses a router that grew one. The budget only goes down with the refactor; only the user raises it.

  ../.venv/bin/python -m pytest tests/test_router_principles.py -q
"""
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERN = re.compile(r"\bre\.compile\(|\bre\.(?:search|match|fullmatch|findall|finditer|sub|split)\(\s*r?[\"']")


def router_files():
    return [os.path.join(HERE, "app", "router.py")] + sorted(glob.glob(os.path.join(HERE, "app", "route", "*.py")))


def count_patterns():
    return {os.path.relpath(f, HERE): len(PATTERN.findall(open(f, encoding="utf-8").read())) for f in router_files()}


def test_router_word_patterns_within_budget():
    budget = json.load(open(os.path.join(HERE, "router_budget.json"), encoding="utf-8"))["word_patterns"]
    counts = count_patterns()
    total = sum(counts.values())
    assert total <= budget, (f"the router has {total} word patterns, the budget is {budget} ({counts}). A new word rule is a patch: "
                             "name the pattern of misreadings and fix it structurally, or ask the user to raise router_budget.json")


if __name__ == "__main__":   # (the Stop hook and the user: one line, no pytest)
    budget = json.load(open(os.path.join(HERE, "router_budget.json"), encoding="utf-8"))["word_patterns"]
    total = sum(count_patterns().values())
    print(f"router word patterns: {total} of {budget}")
    raise SystemExit(0 if total <= budget else 1)
