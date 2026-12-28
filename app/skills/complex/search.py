"""Complex mode's tool search: what is written by or about a group, in one kind of material (comments, own posts, tobacco evidence,
profile facts). The request, headed with the material's own words, is read by the router and run through the ordinary search
(run_request.py). Everything about the tool is here (17 Dec 2026, moved from app/tools.py unchanged): what the planner reads, its
settings, its checks, the code that runs it, and what the user sees."""
from ..base import Tool
from .groups import one_of, text_field
from .run_request import run_request

DESCRIPTION = "search (`material` and what to look for in it as `request`)"

# a search's kind of material, typed by the planner: code writes how the router is asked for it, and checks the reading carries its
# source (4 Dec 2026: "comments under MEPs' own posts since September" was read once as their own posts, and the comments of the
# 307 who voted against were never searched)
MATERIAL = {"comments": ("What commenters say in the comments under their posts", ["comments", "comment_cards"]),
            "own_posts": ("What they write in their own social-media posts", ["posts"]),
            "tobacco_evidence": ("Their tobacco evidence on record (meetings, parliamentary questions, plenary speeches, press)", ["tobacco"]),
            "facts": ("Their profile facts", ["facts"])}
# each search material as the asks' material (route/asks.py MATERIALS), for the conditions it can take (asks.conditions_for)
AS_ASK_MATERIAL = {"comments": "comments", "own_posts": "own_posts", "tobacco_evidence": "evidence", "facts": "facts"}

FIELDS = {"material": lambda store: one_of(sorted(MATERIAL)), "request": text_field}


def check(s, c):
    return [f"{c.where}: a search step needs its material"] if s.get("material") not in MATERIAL else []


async def run(ctx, k, s, handle):
    lead, need = MATERIAL[s["material"]]
    return await run_request(ctx, k, s, handle, material=(lead, need, AS_ASK_MATERIAL.get(s.get("material"))))


def shown(ctx, out):
    r = ctx.results[out["part"] - 1]["res"] if out.get("part") else {}
    # (a passage keeps its member in its metadata: x["md"]["member_id"])
    found = {x.get("member_id") or (x.get("md") or {}).get("member_id") for key in ("passages", "comments", "members")
             for x in (r or {}).get(key) or [] if isinstance(x, dict)} - {None, ""}
    return f"{sum(len((r or {}).get(key) or []) for key in ('passages', 'comments')):,} found, for {len(found):,} MEPs"


def step_text(s, label):
    req = (s.get("request") or "").strip().rstrip(".")
    lead = MATERIAL.get(s.get("material"), ("Searching", []))[0]
    return f"{lead}{': ' + req if req else ''} · {label}"


TOOL = Tool(name="search", description=DESCRIPTION, fields=FIELDS, run=run, check=check, step_text=step_text, shown=shown)
