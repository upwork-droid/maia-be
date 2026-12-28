"""The shape every skill has (15 Dec 2026). A skill is one kind of work MAIA can take a question into, packaged whole: when it
applies, when it can take over a question the ordinary search left unfinished, and how it runs (its instructions, tools and checks
live in its own module). main.prepare reads the question, then asks the skills; the answer step is shared.

Why a package and not a branch in main.prepare: complex mode grew into main.py as three separate calls (4-9 Dec), its entrance
decided in code in three places and its answer pieces added around it; a second mode (deep dive) would have doubled that. Here a
skill is added by writing one module and listing it in skills/__init__.py."""
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Optional



def reading_record(rt):
    """What the router read the question as, for the question log (23 Dec 2026): the question rewritten to stand alone, its asks and
    the conditions it found. The log kept only the words typed, so a follow-up ("let's do <name>") that lost the earlier question's
    "more than 300 comments" couldn't be traced to the router or the planner."""
    rt = rt or {}
    return {"standalone_question": rt.get("standalone_question"),
            "asks": [{k: a.get(k) for k in ("text", "material", "capability", "who_from", "uses_previous", "answerable")}
                     for a in rt.get("asks") or []],
            **{k: rt.get(k) for k in ("member_ids", "date_from", "date_to", "platform", "sentiment", "about_one_post")
               if rt.get(k) not in (None, [], "")}}

@dataclass
class Turn:
    """One question as main.prepare has read it: everything a skill may use, and nothing it has to reach back into main.py for."""
    body: Any                  # the request (ChatIn)
    question: str
    rt: dict                   # the whole question's reading (router.route)
    history: list
    store: Any
    ticked: Any                # the sources the user ticked ("auto" = all)
    user_filters: dict
    timings: dict
    t0: float
    may_split: bool            # the question may be taken apart: no name to choose first, nothing illegal, nothing blocking a split
    pieces: list = field(default_factory=list)   # the reading's asks as pieces (main.ask_pieces)
    trace: Optional[dict] = None
    progress: Any = None       # the stream's progress callback (each step as it starts and ends)
    kit: SimpleNamespace = None   # main.py's shared pieces: search, write (the answer step), carried_who, covered, limit_line


class Skill:
    name = "skill"

    def applies(self, turn: Turn) -> bool:
        """Take this question from the start."""
        return False

    def rescues(self, turn: Turn, missing=(), nothing_found=False) -> bool:
        """Take over a question the ordinary search left unfinished: asks without material (missing), or nothing found at all."""
        return False

    async def run(self, turn: Turn):
        """What main.prepare returns (the shared answer step's output), or None: the skill gave nothing, the caller goes on."""
        raise NotImplementedError


@dataclass(frozen=True)
class Tool:
    """One tool a skill's planner can use, whole in one file (17 Dec 2026): what the planner reads, the settings it fills in, what a
    later step can use of its result, its own checks, the code that runs it, and what the user sees. Before, complex mode's four
    tools were spread over five places in app/tools.py, and one list of settings for all of them said nothing of which was whose."""
    name: str
    description: str                    # what the planner reads about it, word for word, in its list of tools (planner.tools_text)
    fields: dict                        # its settings: name -> function(store) -> the JSON schema of the value (allowed values from the data)
    run: Callable                       # async (ctx, k, step, handle) -> what it found, for the steps after it and the trace
    makes: frozenset = frozenset()      # what a later step can use of its result: "" (the step itself), ".against", ".top" …
    accepts: Optional[Callable] = None  # (suffix, by) -> a further reference it makes when asked ("top:3"), beyond `makes`
    check: Optional[Callable] = None    # (step, context) -> its own problems, in words for the planner
    step_text: Optional[Callable] = None    # (step, label) -> the step as the user sees it ("How MAIA searched")
    result_text: Optional[Callable] = None  # (step, out) -> what it found, in words
    shown: Optional[Callable] = None    # (ctx, out) -> the "found" line after it ran, or None
    group_label: Optional[Callable] = None  # (step, suffix) -> a group it makes, in words, before it runs; None: the skill's words

