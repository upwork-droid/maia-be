"""Constants and helpers used both offline (build_sql.py, ingest_*.py) and online (the API).

Lives inside app/ so it ships in the container; the offline scripts import it from here.
"""
import os
import re
import unicodedata

from .country import C, and_list

_APP = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv():
    """maia-be/.env (KEY=value lines) -> os.environ. For the API keys the .env wins over the shell (e.g. an older
    OPENAI_API_KEY exported in ~/.zshrc); other settings can still be overridden on the command line (CHAT_MODEL=... ).
    There is no .env in the container: Cloud Run's env vars apply there. NO_DOTENV=1 (set by tests/conftest.py) skips it: its key
    replaced the tests' fake one, so the tests' unstubbed calls were paid (15 Dec 2026)."""
    p = os.path.join(os.path.dirname(_APP), ".env")
    if os.path.exists(p) and os.environ.get("NO_DOTENV") != "1":
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k == "OPENAI_API_KEY":
                    os.environ[k] = v
                else:
                    os.environ.setdefault(k, v)


_load_dotenv()

# One embedding model + size for both collections and for the questions (OpenAI, with OPENAI_API_KEY). Stored in each
# collection's metadata and checked at startup.
EMBED_MODEL = "text-embedding-3-large"
EMBED_DIMS = 1024

CARDS = "cards"
COMMENTS = "comments"
PLATFORM_CARDS = "platform_cards"   # MAIA: per-platform cards (LinkedIn first)
# the platforms whose post TEXTS MAIA holds (platform_posts / platform_cards; maia-ingest OWN_POSTS): one list for every rule and text,
# in country/eu.json (institution.own_post_platforms); main.py checks at startup that maia-db holds the same platforms
OWN_POST_PLATFORMS = tuple(C["institution"].get("own_post_platforms", []))
OWN_POST_WORDS = and_list(OWN_POST_PLATFORMS)   # "LinkedIn, X and Facebook"
PLATFORM_POSTS = "platform_posts"   # MAIA: single posts (LinkedIn first)
POST_TOPICS = "post_topics"   # MAIA: the topics of an MEP's own posts on one platform (maia-db 021), as the dashboard shows them

# A keyword written in capitals, 2-5 letters (WHO, US, CAP, NATO, EU), is an abbreviation: it matches only in capitals, or "WHO"
# would bring every "who" (62,651 of 0.8M comments against 1,134 "WHO"). Costs the few lower-case spellings ("Nato": 4%, "eu": 1%).
def is_abbreviation(word):
    return bool(re.fullmatch(r"[A-Z]{2,5}", word or ""))

# the four "Search in" sources of the chat panel
SOURCES = ("tobacco", "comment_cards", "comments", "facts", "posts")   # posts: the MEPs' own posts (LinkedIn now)

# card category -> the two branches of the cards collection (plan 1.2.1)
POINT_TYPE = {
    "evidence": "evidence",
    "diet": "diet",
    "comments_loved_for": "praised",
    "comments_criticised_for": "criticised",
    "comments_posts_about": "posts_about",
    "comments_theme": "theme",
}
BRANCH = {"evidence": "public_record", "diet": "public_record"}   # everything else in POINT_TYPE is "commenters"

# a theme's stance -> the cards' sentiment field (and back, for filtering raw comments by theme_stance)
STANCE_TO_SENTIMENT = {"supportive": "praised", "critical": "criticised", "mixed": "mixed", "neutral": "neutral"}
SENTIMENT_TO_STANCE = {v: k for k, v in STANCE_TO_SENTIMENT.items()}
# the comment cards' own vocabulary (legend: supportive · mixed · neutral · critical; off-topic comments are in neutral themes)
CARD_STANCES = ["supportive", "mixed", "neutral", "critical"]

# Japanese party post -> English title.  This is needed by the online API as
# well as the offline build scripts, so keep it in app/ (the only Python
# package copied into the production container).
PARTY_TITLE_EN = dict(C["parties"]["post_titles_local_to_en"])   # from app/country/<code>.json


def to_sentiment(values):
    """Card words or internal words -> the internal sentiment values stored in Chroma (supportive -> praised, critical -> criticised)."""
    out = []
    for v in values or []:
        v = STANCE_TO_SENTIMENT.get(v, v)
        if v in ("praised", "criticised", "mixed", "neutral") and v not in out:
            out.append(v)
    return out

# the comment files use lower case; the cards use these spellings
# the platforms, in the dashboard's order (maia-db api.platform_name spells them the same); a new platform = one entry here
PLATFORM_NAMES = {"facebook": "Facebook", "instagram": "Instagram", "x": "X", "youtube": "YouTube", "linkedin": "LinkedIn", "tiktok": "TikTok"}


def branch_of(category):
    return BRANCH.get(category, "commenters")


def sentiment_of(category, stance=None):
    pt = POINT_TYPE.get(category)
    if pt in ("praised", "criticised"):
        return pt
    if pt == "posts_about":
        return "topic"
    if pt == "theme":
        return STANCE_TO_SENTIMENT.get(stance or "", "neutral")
    return None


def normalise_name(s):
    """NFKC, no spaces, lower case: '例 たろう' == '例たろう', 'Ex'Ample Name' == "ex'amplename"."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    return re.sub(r"\s+", "", s)


def normalise_text(s):
    """For exact-duplicate detection of comments: NFKC, lower case, no punctuation/emoji, single spaces."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


class Embedder:
    """texts -> vectors. Same object offline (ingest) and online (questions)."""

    def __init__(self):
        from openai import OpenAI
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set (environment or 6_chatbot/.env)")
        self.client = OpenAI(max_retries=8, timeout=120)

    def __call__(self, texts):
        texts = list(texts)
        r = self.client.embeddings.create(model=EMBED_MODEL, input=texts, dimensions=EMBED_DIMS)
        return [d.embedding for d in sorted(r.data, key=lambda d: d.index)]


# The panel puts the ids of the sources an answer cited under it, in the conversation it sends back (tail.html): a question about
# that answer ("what do you mean when you say …?") gets the same material again. A new search alone found other comments, and the
# model then disowned its own sourced points (18 Nov). For the code only: the AI models never see the line.
SOURCES_LINE = "[Sources of this answer:"


def earlier_source_ids(history):
    """(comment ids, card ids) the most recent answer cited; ([], []) when it has no ids line."""
    for h in reversed(history or []):
        if h.get("role") != "assistant":
            continue
        c = h.get("content") or ""
        i = c.rfind(SOURCES_LINE)
        if i < 0:
            return [], []
        parts = [x.strip() for x in c[i + len(SOURCES_LINE):].rsplit("]", 1)[0].split(";")]
        return [x[2:] for x in parts if x.startswith("c:")], [x[2:] for x in parts if x.startswith("k:")]
    return [], []


def without_sources_line(text):
    i = (text or "").rfind(SOURCES_LINE)
    return text if i < 0 else text[:i].rstrip()


# The posts each answer linked (18 Dec 2026): the panel sends them with the answer, as its "posts" (main.PostTrace: the [post n] mark
# the answer wrote, the post's platform and id, whose it is, its date and first words). A follow-up that picks one of them ("the cut
# fuel one", "the second one", "the Facebook one from March") is read by the router against this list (router.EARLIER_POSTS, the
# reading's earlier_post) and the post skill takes the post's id from here, never from the AI. Before, nothing of the posts an answer
# linked reached the next question, and "the cut fuel one" was searched among all of the MEP's 4,180 posts and missed (local test).
POST_MARK = re.compile(r"\[post\s*(\d+(?:\.\d+)?)\]", re.I)   # a source number: 4, or 2.3 in an answer in parts (parts.py)


def earlier_posts(history):
    """Every post the conversation's answers linked, the newest answer first, each once: [{label "P1", platform, post_id, member, date,
    words, "marks": [(history index of an answer, its [post n] mark there or None), …]}]."""
    out, at = [], {}
    for k in range(len(history or []) - 1, -1, -1):
        h = history[k]
        if h.get("role") != "assistant":
            continue
        for p in h.get("posts") or []:
            key = (p.get("platform"), str(p.get("post_id") or ""))
            if not key[1]:
                continue
            if key not in at:
                at[key] = {**{x: p.get(x) for x in ("platform", "post_id", "member", "date", "words")}, "label": f"P{len(out) + 1}", "marks": []}
                out.append(at[key])
            at[key]["marks"].append((k, p.get("n")))
    return out


def post_labels(posts):
    """{history index: {mark n as text: label}}: each answer's [post n] marks as the conversation's labels (router.router_turns)."""
    out = {}
    for p in posts:
        for k, n in p["marks"]:
            if n is not None:
                out.setdefault(k, {})[str(n)] = p["label"]
    return out


def find_earlier_post(history, label):
    """The post a label names (the router's earlier_post), from the conversation's own list; None when there is no such label."""
    return next((p for p in earlier_posts(history) if p["label"] == label), None)

# the member measures counted on their own posts and the comments there, over the data's dates (retriever: the dates said with them;
# route/material.final: no kind-of-point filter beside them)
ACTIVITY = {"posts", "reactions", "comments_total", "comments", "pct_critical", "pct_supportive"}
