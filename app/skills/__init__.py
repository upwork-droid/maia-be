"""MAIA's skills (15 Dec 2026): the kinds of work a question can be taken into, each one package (skills/base.py says the shape).
A question none of them takes goes the ordinary way: one reading, one search (app/retriever.py). Listed in the order they are asked."""
from .base import Skill, Turn
from .complex import COMPLEX
from .post import POST

# (the post deep dive first: a question about one post is about that post, however many asks it has)
SKILLS = (POST, COMPLEX)


def chosen(turn):
    """The skill that takes this question from the start, or None."""
    return next((s for s in SKILLS if s.applies(turn)), None)


def rescuer(turn, missing=(), nothing_found=False):
    """The skill that can take over a question the ordinary search left unfinished, or None."""
    return next((s for s in SKILLS if s.rescues(turn, missing, nothing_found)), None)


__all__ = ["Skill", "Turn", "SKILLS", "chosen", "rescuer"]
