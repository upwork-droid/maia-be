"""The shape every skill has (15 Dec 2026). A skill is one kind of work MAIA can take a question into, packaged whole: when it
applies, when it can take over a question the ordinary search left unfinished, and how it runs (its instructions, tools and checks
live in its own module). main.prepare reads the question, then asks the skills; the answer step is shared.

Why a package and not a branch in main.prepare: complex mode grew into main.py as three separate calls (4-9 Dec), its entrance
decided in code in three places and its answer pieces added around it; a second mode (deep dive) would have doubled that. Here a
skill is added by writing one module and listing it in skills/__init__.py."""
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Optional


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
