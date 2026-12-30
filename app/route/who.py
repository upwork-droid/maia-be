"""Who a question is about: names, the list on screen, the conversation's members, described members, the who-filters.
Moved from app/router.py (1 Dec 2026, router refactor phase 2)."""
import re

from ..country import C
from ..names import CONTEXT_WORDS, WORDS, clean_name, name_key
from .patterns import (CHOICE_CUE, CORRECTION, EXCEPT_WORDS, LISTED, ORDINALS, OWN_GROUP, PAST_WORDS, POINT_BACK,
                       POINT_TO_LIST, POINTS_AT_GROUP, POINTS_AT_MEMBER, POSITION_WORDS, PRONOUNS, STATE_ADJ, WHO_POST)
from .reading import OWNER, Fields
from ..scope import WITH_RECORD

# the fields that say who a question is about (the reading's description of a group, read again when none came out)
WHO_KEYS = ("member_names", "party", "ep_group", "member_state", "gender", "tobacco_seat", "evidence_type", "posts", "committees")


def listed_names(history, store, skip=0):
    """The member_ids of the most recent "[Listed under this answer, in order: …]" in the history (the panel appends it; old saved
    chats have English names only), or of the one before it (skip=1: the panel keeps the two newest lists). None = no such list."""
    by_ja = {m["name_ja"]: m["member_id"] for m in store.members}
    by_en = {m["name_en"]: m["member_id"] for m in store.members}
    for h in reversed(history or []):
        c = h.get("content") or ""
        i = c.rfind(LISTED)
        if h.get("role") == "assistant" and i >= 0 and skip:
            skip -= 1
            continue
        if h.get("role") == "assistant" and i >= 0:
            ids = []
            for x in c[i + len(LISTED):].split("]", 1)[0].split(";"):
                x = re.sub(r"^\s*\d+\.\s*", "", x).strip()
                m = re.fullmatch(r"(.*?)\s*\(([^()]*)\)", x)
                mid = (by_ja.get(m[2]) or by_en.get(m[1])) if m else by_en.get(x)
                if mid:
                    ids.append(mid)
            return ids
    return None


def listed_members(history, ref, store, skip=0):
    """listed_ref -> member_ids from the list on screen (skip=1: the list before it, for a correction)."""
    if not isinstance(ref, dict) or ref.get("which") not in ("all", "positions", "all_except"):
        return []
    ids = listed_names(history, store, skip) or []
    pos = {p for p in ref.get("positions") or [] if isinstance(p, int)}
    if ref["which"] == "positions":
        return [ids[p - 1] for p in sorted(pos) if 0 < p <= len(ids)]
    if ref["which"] == "all_except":
        return [x for n, x in enumerate(ids, 1) if n not in pos]
    return ids


def member_label(store, mid):
    m = store.by_id[mid]
    return f"{m['name_en']} ({m['member_state_name']}, {m['ep_group'] or m['party']})"


def decide_who(store, question, out, found, ambiguous, who_ids, listed, focus, choice, has_filter, ticked, guesses, written=None, who_from=None):
    """Who the question is about: the one place this is decided, in one order. -> (member_ids, confirm or None, stayed on the conversation).
      1. the user's answer to a pop-up       2. the list on screen       3. names the user wrote (a clash with the ticked member asks)
      4. the conversation's member           5. people the question describes       6. a guess (PM, a surname): can only ask, never decide"""
    label = lambda i: member_label(store, i)   # noqa: E731
    named = list(dict.fromkeys(found.values()))
    typed = list(dict.fromkeys((written or {}).values()))
    in_chat = [i for i in named if i in focus and i not in typed]
    strays = [i for i in named if i not in typed and i not in focus]
    described = list(dict.fromkeys(who_ids))
    people = any(out.get(k) for k in ("party", "ep_group", "member_state", "posts", "committees"))
    unclear = any(ambiguous.values())

    def ask(question_text, options):
        return {"kind": "focus", "question": question_text, "options": options, "none": "Cancel"}

    if choice in store.by_id:
        return [choice], None, False
    if choice == "stay":
        return list(ticked or focus), None, True
    if listed:
        return named, None, False
    if choice == "all":
        return described, None, False
    if ticked:   # the ticked member decides, unless the user wrote someone else
        clash = [i for i in dict.fromkeys(typed + described) if i not in ticked]
        if clash and choice != "stay":
            opts = [{"id": i, "label": label(i)} for i in ticked]
            opts += ([{"id": i, "label": label(i)} for i in clash] if len(clash) <= 5 else
                     [{"id": "all", "label": f"The {len(clash)} members described in this question"}])
            return [], ask("You wrote one member and have another ticked. Who is this about?", opts), False
        return named, None, False
    if typed:
        if any(not v and not name.startswith("[") for name, v in ambiguous.items()):   # a name that fits nobody; a description that fits nobody never drops a written name
            return [], None, False
        points_back = POINTS_AT_MEMBER.search(question) or (len(typed) == 1 and POINTS_AT_GROUP.search(question))
        compared = list(focus) if out["query_type"] == "compare" and points_back else []
        return list(dict.fromkeys(typed + compared + (described if not focus else []))), None, False
    if focus:
        if choice == "stay":
            return list(focus), None, True
        if choice == "all":
            return described, None, False
        if strays:
            return [], ask("Who is this about?", [{"id": "stay", "label": ", ".join(label(i) for i in focus)}]
                           + [{"id": i, "label": label(i)} for i in strays]), False
        if unclear:
            return [], None, False   # "which member do you mean?" (below)
        if any(not v and not name.startswith("[") for name, v in ambiguous.items()):
            return [], None, False
        if people and any(not v for v in ambiguous.values()) and not history_reference(question):
            return [], None, False
        if described and people and who_from == "question" and not POINTS_AT_MEMBER.search(question):
            # "and the ECR group as a whole?" after one of its MEPs: the group the question describes, never "who is this about?"
            # (conv-07). The reading's who_from, not the words "as a whole" (group 6, 1 Dec 2026)
            return described, None, False
        if described and set(described) - set(focus) and not POINTS_AT_MEMBER.search(question):
            options = [{"id": "stay", "label": ", ".join(label(i) for i in focus)}]
            options += ([{"id": i, "label": label(i)} for i in described] if len(described) <= 5 else
                        [{"id": "all", "label": f"The {len(described)} members described in this question"}])
            return [], ask("Who is this about?", options), False
        if in_chat:
            return in_chat, None, True
        # a question about the previous answer ("what do you mean by that?") is about the same members: never "is this still about …?"
        follows = True if out.get("about_earlier_answer") else out.get("follows_member")
        if follows is True:
            return list(focus), None, True   # what else the question sets (a filter, an evidence type) narrows this member's material
        if follows is None and not history_reference(question) and not POINTS_AT_MEMBER.search(question) and out.get("topic_keywords"):
            follows = False   # a topic question that points back at nobody covers everyone: it asked "is this still about …?" (h-d06)
        if follows is False or out["query_type"] == "out_of_scope":
            return described, None, False
        if has_filter or people or (out["query_type"] == "count_rank" and (out.get("table") or {}).get("metric") == "list"):
            return described, None, False
        names = ", ".join(label(i) for i in focus)
        return [], ask(f"Is this still about {names}, or about all members?", [{"id": "stay", "label": names}, {"id": "all", "label": "All members"}]), False
    if strays and not history_reference(question):
        return [], ask("Who is this about?", [{"id": i, "label": label(i)} for i in strays]
                       + [{"id": "all", "label": "All members"}]), False
    if named or described or unclear or people or has_filter or out["query_type"] == "out_of_scope":
        return list(dict.fromkeys(named + described)), None, False
    guess = list(dict.fromkeys(guesses))
    if guess:
        names = ", ".join(label(i) for i in guess)
        return [], ask(f"Is this about {names} specifically, or about all members?", [{"id": i, "label": label(i)} for i in guess]
                       + [{"id": "all", "label": "All members"}]), False
    return [], None, False


def group_names(store):
    """The political groups as THIS store's people carry them, with what people call them (the country file's aliases): an MEP's is
    "Renew Europe", a Commissioner's "Renew". By the country file's names alone, "which S&D Commissioners …" was read right, then
    changed to the Parliament's long name, which no Commissioner has, and answered "there are none" (30 Dec 2026). A group nobody
    here belongs to keeps its name and counts 0."""
    held = store.enums["ep_group"]
    return {next((v for v in held if v == g or v.lower() in al), g): al for g, al in C["parties"]["aliases"].items()}


def _describes(store, mid, text):
    """Does the reply describe this member: their EP group (its aliases in the country file, singular too: "socialist"), their
    national party or their member state (its name or adjective)?"""
    m = store.by_id[mid]
    words = [a for a in group_names(store).get(m.get("ep_group") or "", [])] + [m.get("party") or "", m.get("member_state_name") or ""]
    words += [adj for adj, state in STATE_ADJ.items() if state == m.get("member_state_name")]
    words += [w[:-1] for w in words if w.endswith("s") and len(w) > 4]
    return any(w and re.search(r"(?<!\w)" + re.escape(w.lower()) + r"(?!\w)", text) for w in words)


def who_words(store, question):
    """The EP groups, national parties and member states a question names in so many words (the country file's group aliases,
    singular too; member-state adjectives): the safety net when the router set none of them. -> {field: [values]}"""
    t = (question or "").lower()
    hit = lambda w: bool(w) and re.search(r"(?<!\w)" + re.escape(w.lower()) + r"(?!\w)", t)   # noqa: E731
    out = {}
    groups = [g for g, al in group_names(store).items() if any(hit(a) or (a.endswith("s") and len(a) > 4 and hit(a[:-1])) for a in al)]
    parties = [p for p in store.enums["party"] if len(p) >= 3 and hit(p)]
    states = [st for st in store.enums["member_state"] if hit(st)] + [st for adj, st in STATE_ADJ.items() if hit(adj)]
    for k, v in (("ep_group", groups), ("party", parties), ("member_state", states)):
        if v:
            out[k] = list(dict.fromkeys(v))
    return out


def answers_pending(store, question, pending):
    """A reply to "which member do you mean?": a first name fitting exactly one member the pop-up offered, or (a short reply, or one
    that says it chooses) a description only one of them fits: their group, party or member state, or their place in the list
    offered ("the second"). Given names aren't read from a question in general (many are everyday words); here the list of who
    it can be is already on the table. -> ({name asked about: member_id}, picked by a description?)"""
    words = {name_key(w) for w in WORDS.findall(question or "")}
    text = (question or "").lower()
    choosing = len(WORDS.findall(question or "")) <= 3 or bool(CHOICE_CUE.search(question or ""))
    picked, described = {}, False
    for raw, cands in (pending or {}).items():
        cands = [c for c in cands if c in store.by_id]
        hit = [c for c in cands if ({name_key(store.by_id[c]["given_en"])} | {name_key(w) for w in store.by_id[c].get("given_words") or ()}) & words
               or (len(store.by_id[c]["given_ja"]) >= 2 and store.by_id[c]["given_ja"] in question)]
        if len(hit) != 1 and choosing:
            hit = [c for c in cands if _describes(store, c, text)]
            pos = [n for w, n in ORDINALS.items() if re.search(rf"\b{w}\b", text)]
            if len(hit) != 1 and len(pos) == 1 and cands and abs(pos[0]) <= len(cands):
                hit = [cands[pos[0] - 1 if pos[0] > 0 else -1]]
            described = described or len(hit) == 1
        if len(hit) == 1:
            picked[raw] = hit[0]
    return picked, described


def history_reference(question):
    return bool(POINTS_AT_MEMBER.search(question) or re.search(r"\b(they|them|their)\b", question, re.I))


# ---------------------------------------------------------------- the stage's steps (router.STEPS), in the order route() runs them

NO_COMMITTEES = "no committee memberships held"   # marks a committee asked of people the data holds no committees for (answer.py says it)
PEOPLE_WORDS = {name_key(w) for w in ("MEP", "MEPs", "Commissioner", "Commissioners", "one", "ones")}


def _description(store, name):
    """A "name" that only describes: every word is a group, a country or a word for these people ("the Italian Commissioner") -> what it
    describes ({field: values}), else {}. One word more and it may be a person nobody here is, which is said, never guessed."""
    if store.names.mentions(name):
        return {}
    rest = [w for w in WORDS.findall(name) if name_key(w) not in CONTEXT_WORDS | PEOPLE_WORDS and not who_words(store, w)]
    return {} if rest else who_words(store, name)


def named(r):
    """The names and groups the reading wrote, checked against the question's own words before anything reads them."""
    out, question, store = Fields("who", r.out), r.question, r.store
    # a pronoun or a question word is never a name: "which of her Facebook posts …" came back with member_names ["her"] and the
    # reply "I couldn't find a member called 'her'" (h-e02, 27 Nov)
    out["member_names"] = [n for n in out.get("member_names") or [] if name_key(clean_name(n)) not in CONTEXT_WORDS | PRONOUNS]
    for n in list(out["member_names"]):
        said = _description(store, n)
        if said:   # "couldn't find a member called 'the Italian Commissioner'" (30 Dec 2026): the group or country it says, as a filter
            out["member_names"] = [x for x in out["member_names"] if x != n]
            for k, v in said.items():
                out[k] = out.get(k) or v
    if r.who_from == "rest":
        # "do the same for the other Lega MEPs with strong ties": who it is comes from the group the question names (its words matched
        # against the data's values), never from a name the router copied from the conversation (it stayed on that member, 28 Nov)
        for k, v in who_words(store, question).items():
            out[k] = out.get(k) or v
        if any(out.get(k) for k in ("party", "ep_group", "member_state", "tobacco_seat")):
            out["member_names"] = []
    return out


def lists(r):
    """Guessed names, and the list on screen: whether the question takes its members from it (listed_ref) and which."""
    out, question, history, store = Fields("who", r.out), r.question, r.history, r.store
    if not out.get("member_names") and not any(out.get(k) for k in ("posts", "committees")) \
            and out["query_type"] not in ("count_rank", "out_of_scope"):
        # the router (at effort "none") sometimes leaves out a bare surname (a bare surname with several members: 3 in 24 tries),
        # and the question was then answered for no one in particular instead of asking which one
        topic = {k.lower() for k in out["topic_keywords"]}
        r.guess_names = [s for s in store.surnames_in_text(question) if s.lower() not in topic]
    # a correction refers to the list before the newest one, when the conversation has it
    back = 1 if CORRECTION.search(question) and listed_names(history, store, 1) else 0
    on_screen = listed_names(history, store, back)
    if r.who_from == "question" and not POINT_BACK.search(question):
        # a question about whoever it names or describes itself: "now the other side: who are the tobacco-control MEPs?" is the
        # opposite group, never a narrowing of the list on screen (which held the industry-aligned ones: nobody was left, c-p03,
        # 30 Nov). The reading's who_from (group 6, 1 Dec 2026); a word pointing back still means the list
        out["listed_ref"] = None
        on_screen = None
        out["member_names"] = [n for n in out.get("member_names") or [] if store.names.mentions(question, [n])]
    if back and not out.get("listed_ref") and r.who_from in ("list_all", "list_some"):
        out["listed_ref"] = {"which": "all", "positions": []}   # "no, I meant the Lega ones": the Lega ones OF that list
    if back and not any(out.get(k) for k in ("party", "ep_group", "member_state")):
        out.update(who_words(store, question))   # "the PfE ones instead": the router set no group (1 run in 16, 27 Nov)
    for field in ("member_state", "ep_group", "party"):
        # the ones the question leaves out, as the reading wrote them (its *_except fields, 4 Dec 2026: before, a word rule found them
        # after "except" / "other than" … and missed "non-French"): every other value, or the named ones less those
        gone = out.get(field + "_except") or []
        if gone:
            allv = store.enums.get(field) or []
            keep = [v for v in (out.get(field) or []) if v not in gone] or [v for v in allv if v not in gone]
            out[field] = keep if keep != allv else []
    named_groups = {k: v for k, v in who_words(store, question).items() if not out.get(k + "_except")}.get("ep_group")
    if named_groups and out.get("ep_group") and not set(named_groups) & set(out["ep_group"]):
        out["ep_group"] = named_groups   # the question names the group in so many words: "Greens/EFA" was read as ECR (1 run in 74)
    if not out.get("listed_ref") and on_screen and POINT_TO_LIST.search(question):
        if not store.names.mentions(question, out.get("member_names")):
            out["listed_ref"] = {"which": "all", "positions": []}   # copying only some names must not shrink the list
    names_someone = bool(out.get("member_names")) and bool(store.names.mentions(question, out.get("member_names")))
    if out.get("listed_ref") and not POINT_BACK.search(question) and (OWN_GROUP.search(question) or names_someone):
        out["listed_ref"] = None   # the question says who it is about and nothing points back: "the members" = all, "X" = X
    ref = out.get("listed_ref") or {}
    if (ref.get("which") == "positions" and not POSITION_WORDS.search(question)) or (ref.get("which") == "all_except" and not EXCEPT_WORDS.search(question)):
        out["listed_ref"] = {"which": "all", "positions": []}
    r.back, r.on_screen = back, on_screen
    r.listed = listed_members(history, out.get("listed_ref"), store, back)
    if r.listed and not POINT_BACK.search(question):
        # a group named that nobody on the list belongs to, where the whole list is ONE other value of the same field: the same
        # question for that group, never the list narrowed to it ("what about the German market?" after a brief on Italy's MEPs
        # answered "none of the 39 on that list is from Germany", 2 Dec 2026). Checked against the data; a word pointing back
        # ("which of them are German?") keeps the list, and the answer is that none are
        for field, attr in (("member_state", "member_state_name"), ("ep_group", "ep_group"), ("party", "party")):
            asked, on_list = set(out.get(field) or []), {store.by_id[i].get(attr) for i in r.listed if i in store.by_id}
            if asked and len(on_list) == 1 and not asked & on_list:
                out["listed_ref"], r.listed = None, []
                break
    if r.rest and (on_screen or r.focus_members):
        # "and the other Italian MEPs, the ones without strong ties?" after a list: the group the question describes WITHOUT the
        # list's members (decide), never the list or a part of it. The ask says so (who_from rest, asks.reading), whatever
        # word points at the list (phase 4, 1 Dec 2026)
        # The rest of the member being discussed too: "do the same for the other Lega MEPs" after one of them (group 6)
        out["listed_ref"] = None
        r.listed, r.rest_of = [], list(on_screen or [i for i in r.focus_members if i in store.by_id])
    return out


def read_again(r):
    """What lies behind a GROUP is asked ("what else about their ties?"), but no group came out: no names, no list on screen
    (chats saved before the list was sent), no filter. The rewritten question describes the group in full ("… the members
    the retailers' newspaper reported at caucus meetings"): router.read_again routes that once more, alone, and resolve()
    takes its description of who (material.evidence its evidence kind)."""
    out = r.out
    return bool(out.get("explain_listed_members") is True and r.history and not r.listed and out.get("tobacco_searched") is None
                and not any(out.get(k) for k in WHO_KEYS) and out["standalone_question"].strip() != r.question.strip())


def resolve(r):
    """The names, the list, the pop-up answer and the described members -> member_ids found, unclear names, guesses."""
    out, question, store = Fields("who", r.out), r.question, r.store
    known_names, pending_names = r.known_names, r.pending_names
    for k in WHO_KEYS + ("tobacco_searched",):
        if OWNER[k] == "who" and r.again.get(k) not in (None, []):
            out[k] = r.again[k]   # the question read again, alone (read_again)
    listed, guess_names = r.listed, r.guess_names
    if listed:   # "which of these …": exactly the members of the list on screen (the router copying 50 names dropped 6–8) …
        # … plus a member the question names in full who is not on it ("how does X compare with them?" dropped X, 19 Nov)
        # (a surname alone too, when it is clear: the conversation's names settle it. "is Musterfrau more or less criticised than
        # them?" dropped Musterfrau, who isn't on the list, c-q04, 30 Nov; an unclear one is never added)
        whole = dict(store.names.mentions(question))
        in_chat = [i for i in r.focus_members or [] if i in store.by_id]
        extra = [mid for mid in store.resolve_map(whole, known_names, in_chat)[0].values() if mid not in listed] if whole else []
        listed = listed + list(dict.fromkeys(extra))
        out["member_names"] = [store.by_id[i]["name_en"] for i in listed]
    focus = [i for i in r.focus_members or [] if i in store.by_id]
    mentions = {} if listed else store.names.mentions(question, out.get("member_names"))
    topics = {name_key(w) for k in out["topic_keywords"] for w in re.findall(r"\w+", k)}
    as_topics = [raw for raw, whole in mentions.items() if not whole and name_key(raw) in topics and out["query_type"] != "compare"]
    if as_topics:
        topic_ids = set(store.resolve(as_topics)[0])
        topic_names = {name_key(raw) for raw in as_topics}
        mentions = {raw: whole for raw, whole in mentions.items() if raw not in as_topics}
        out["member_names"] = [raw for raw in out.get("member_names") or [] if name_key(raw) not in topic_names and not set(store.resolve([raw])[0]) & topic_ids]
    if not out.get("member_names") and out["query_type"] == "topic_search":
        uncertain = [raw for raw, whole in mentions.items() if not whole and store.names.possible_topic(question, raw)]
        guess_names = guess_names + uncertain
        mentions = {raw: whole for raw, whole in mentions.items() if raw not in uncertain}
    rewrite = out["standalone_question"]
    if mentions:
        found, ambiguous = store.resolve_map(mentions, known_names, focus)
        written = dict(found)
        out["member_names"] = list(mentions)
        # the AI's rewrite is what resolves a follow-up ("Compare that with Y" -> what commenters criticise X and Y for); replacing it
        # with the user's words left "Compare that with" as the search text. It is kept unless it names a member that neither the
        # question nor the conversation does: then the user's own words are searched.
        in_rewrite = set(store.resolve_map(store.names.mentions(rewrite), None, focus)[0].values())
        if not in_rewrite <= set(found.values()) | set(focus):
            out["standalone_question"] = question
        guess_names = []
    else:
        found, ambiguous = store.resolve_map(out.get("member_names"), known_names, focus)
        # a name the router COMPLETED from a word the user typed ("and Erika?" -> "Erika MUSTERFRAU") was written by the user:
        # it switches the conversation, never "who is this about?" (h-c08, 29 Nov)
        asked_words = {name_key(w) for w in WORDS.findall(question or "")}
        written = {raw: mid for raw, mid in found.items() if mid in store.by_id and (
            ({name_key(store.by_id[mid]["given_en"]), name_key(store.by_id[mid]["surname_en"])}
             | {name_key(w) for w in (store.by_id[mid].get("given_words") or []) + (store.by_id[mid].get("surname_parts") or [])}) & asked_words)}
        # "and Dóra?" right after another member of that family: the first name in the QUESTION says who, even when the router
        # copied the earlier member's name (1 run in 3, 27 Nov). Only within the family already in the conversation.
        family = {name_key(store.by_id[i]["surname_en"]) for i in list(focus) + list((known_names or {}).values()) if i in store.by_id}
        asked = {name_key(w) for w in WORDS.findall(question or "")}
        alt = [m["member_id"] for m in store.members if family and name_key(m["surname_en"]) in family and m["member_id"] not in focus
               and ({name_key(m["given_en"])} | {name_key(w) for w in m.get("given_words") or ()}) & asked]
        if len(alt) == 1 and set(found.values()) <= set(focus):
            found = {store.by_id[alt[0]]["name_en"]: alt[0]}
            ambiguous = {}
            written = dict(found)   # the user wrote this name: it switches the conversation, never "who is this about?" (h-c08)
        if not focus:
            settled = {name_key(raw) for raw in known_names or {}}
            focus = list(dict.fromkeys(mid for raw, mid in found.items() if name_key(raw) in settled))
    # a reply to "which member do you mean?" (or a correction right after one), WHATEVER the router copied as a name: it also
    # copies the reply itself ("the one from the NI", 2 runs in 8) or a name from the history, and then the choice was never read
    picks, described = answers_pending(store, question, pending_names) if pending_names else ({}, False)
    if picks:
        written.update(picks)
        found.update(picks)
        # answered now: the name asked about, and any name in the reply that could be the one chosen ("Nicolas" after "which
        # Bay?" has five Nicolases, one of them the chosen Bay: it asked again, 27 Nov)
        ambiguous = {k: v for k, v in ambiguous.items() if k not in picks and not set(v) & set(picks.values())}
        for raw, mid in picks.items():
            others = set(pending_names.get(raw) or []) - {mid}   # a correction replaces the earlier choice, never adds to it
            for k in [k for k, v in found.items() if v in others]:
                del found[k]
    if described:
        # the reply only chose: a copied phrase naming nobody is no name, and "the one from the EPP" is no group filter (the
        # filter cut the chosen member or emptied the answer: "No MEPs match: the 1 member you described", 27 Nov)
        ambiguous = {k: v for k, v in ambiguous.items() if k in picks}
        found = {k: v for k, v in found.items() if k in picks or v in set(focus) | set(picks.values())}
        out["member_names"] = [store.by_id[m]["name_en"] for m in dict.fromkeys(found.values())]
        for k in ("party", "ep_group", "member_state", "gender", "tobacco_seat"):
            if out.get(k):
                out[k] = [] if isinstance(out[k], list) else None
        in_rewrite = set(store.resolve_map(store.names.mentions(rewrite), None, focus)[0].values())
        if in_rewrite <= set(found.values()):
            out["standalone_question"] = rewrite   # the router's rewrite names the chosen member: search that, not "the one from …"
    ref = out.get("listed_ref")
    named_group = any(out.get(k) for k in WHO_KEYS)
    if isinstance(ref, dict) and ref.get("which") in ("all", "positions", "all_except") and r.on_screen:
        # a follow-up on a list stays on that list: what can't be found on it is said, never answered about everyone
        wrong = [p for p in ref.get("positions") or [] if isinstance(p, int) and not 0 < p <= len(r.on_screen)]
        if wrong:
            ambiguous[f"[position {', '.join(map(str, wrong))} on the list above, which has {len(r.on_screen)} members]"] = []
    elif (isinstance(ref, dict) or POINT_TO_LIST.search(question)) and not named_group and not focus and r.rest_of is None:
        out["list_missing"] = True   # "these members" and nothing to point at: retrieve asks, unless a filter says who
    ids = list(dict.fromkeys(found.values()))
    posts = [p for p in out.get("posts") or [] if isinstance(p, dict)]
    if not ids and not ambiguous and not posts and not out.get("committees"):
        m = WHO_POST.search(question)
        if m:   # only when the phrase IS a government post in the data: a vague "who is the most …" is never read as one
            cand = [{"title": m.group(1).strip(" ?."), "rank": "any", "area": None,
                     "current": False if PAST_WORDS.search(question) else None}]
            t = cand[0]["title"]   # the phrase must BE a post title (exactly, or inside a combined title): never "any post"
            hit = store.q("SELECT 1 FROM posts WHERE LOWER(post) = LOWER(?) LIMIT 1", [t]) or (
                len(t) >= 12 and store.q("SELECT 1 FROM posts WHERE LOWER(post) LIKE LOWER(?) LIMIT 1", [f"%{t}%"]))
            if hit:
                posts = cand
    who_ids, out["who"], unmatched = store.resolve_who(posts, [c for c in out.get("committees") or [] if isinstance(c, dict)],
                                                       [], [], out.get("party") or [])
    kws = r.evidence_words   # the evidence kinds as written (material.evidence matched them to the data's)
    if kws:
        out["who"] = out["who"] + [{"descriptor": f"evidence type: {', '.join(kws)}", "sql": "SELECT DISTINCT evidence_type FROM evidence  -- matched by words",
                                    "params": kws, "members": out["evidence_types"] or ["(no such evidence type)"]}]
    for label in unmatched:
        if out.get("committees") and not store.committee_names and label.startswith("committee"):
            label = NO_COMMITTEES   # nobody was looked for: "no member matches committee ENVI" read as a fact about them
        ambiguous[f"[{label}]"] = []   # a description that matches nobody: say so instead of searching everyone
    # guesses, for the single decision below: words that might be a person, which can only ever lead to a question
    guesses = []
    if guess_names:
        g_found, g_unclear = store.resolve_map(guess_names, known_names, focus)
        guesses += list(g_found.values())
        ambiguous.update(g_unclear)
    r.listed, r.guess_names, r.focus, r.found, r.ambiguous, r.written, r.who_ids, r.guesses = \
        listed, guess_names, focus, found, ambiguous, written, who_ids, guesses
    return out


def decide(r):
    """Who the question is about (decide_who), on the kind of answer the shape stage has settled; then what the conversation
    remembers of it (known names, the pop-up, the members in focus)."""
    out, question, store = Fields("who", r.out), r.question, r.store
    focus_choice, known_names, pending_names, ambiguous = r.focus_choice, r.known_names, r.pending_names, r.ambiguous
    listed, written, focus = r.listed, r.written, r.focus
    ids, conf, kept = decide_who(store, question, r.out, r.found, ambiguous, r.who_ids, bool(listed), focus, focus_choice, r.has_filter,
                                 r.ticked_members or [], r.guesses, written, r.who_from)
    if r.rest_of is not None and focus_choice not in store.by_id:
        # "the rest" of the list on screen or of the members discussed (who.lists): the group the reading describes (its group, party, member state, gender)
        # minus the list. Nobody left: said, never answered about everyone (the scope would otherwise take the whole group, the list too)
        attrs = {"party": "party", "ep_group": "ep_group", "member_state": "member_state_name", "gender": "gender"}
        on_list = set(r.rest_of)
        group = [m for m in store.members if m["member_id"] not in on_list
                 and all(not out.get(k) or m.get(a) in out[k] for k, a in attrs.items())]
        # its tobacco category, checked against the data: kept when it still leaves members beyond the list ("do the same for the
        # other Lega MEPs with strong ties": dropping it took every other Lega MEP, router_cases shapes, 1 Dec 2026), dropped when
        # the list held all of them (the reading copied the list's own category: "the other Italian MEPs, the ones without strong
        # ties" after the strong ones). who.seats then drops the category: the ids carry it
        seat = out.get("tobacco_seat") or []
        ids = [m["member_id"] for m in ([m for m in group if m["tobacco_seat"] in seat] if seat else []) or group]
        conf, kept = None, False
        if not ids:
            ambiguous["[other members of that group: everyone it describes is on the list above]"] = []
    if (listed or kept) and r.who_from == "question" and not POINT_BACK.search(question) and not written and focus_choice not in store.by_id:
        # a follow-up about whoever it describes itself ("and who has the most followers overall?", "and who are most favourable?")
        # covers everyone again, not the rows of the list on screen or the conversation's members: it stayed on the 50 listed and
        # found one member (19 Nov). "Among them" stays. The list's names go with it. The reading's who_from, not the words "most /
        # top" (RANKING_WORDS: group 6, 1 Dec 2026)
        ids, kept, out["listed_ref"], out["member_names"] = list(dict.fromkeys(r.who_ids)), False, None, []
    if focus_choice in ("all", "stay"):
        ambiguous.clear()
    out["focus_kept"] = kept
    if kept:
        focused_names = {store.by_id[i]["name_en"] for i in ids}
        out["who"] = [w for w in out["who"] if w.get("descriptor", "").startswith("evidence type") or focused_names & set(w.get("members") or [])]
    out["who_chosen"] = focus_choice in store.by_id
    named_unclear = next(((n, c) for n, c in ambiguous.items() if c), None)
    if named_unclear and not conf and focus_choice not in store.by_id and focus_choice not in ("all", "stay"):
        conf = {"kind": "name", "name": named_unclear[0], "question": f"Which member do you mean by \"{named_unclear[0]}\"?",
                "options": [{"id": i, "label": member_label(store, i)} for i in named_unclear[1]], "none": "None of these"}
        if named_unclear[0] in r.guess_names:
            conf["options"].append({"id": "all", "label": "All members (search this as a topic)"})
    # the conversation's memory of who a name means: names settled now, and a "did you mean …?" the user has just answered
    known = {k: v for k, v in (known_names or {}).items() if v in store.by_id}
    plural = {raw.split(" #")[0] for raw in written if " #" in raw}   # "the two Bays": all of them, never one person to remember
    if not listed and not conf:
        known.update({raw: mid for raw, mid in written.items() if mid in ids and " #" not in raw and raw not in plural})
    chosen = {}
    for raw, cands in (pending_names or {}).items():
        hit = [c for c in cands if c in ids and c in written.values()] if not conf else []
        if len(hit) == 1:
            known[raw] = hit[0]
            chosen[raw] = cands   # offered once more, for one turn: "no, I meant the socialist one" can still switch (27 Nov)
    out["known_names"] = dict(list(known.items())[-200:])
    out["pending_names"] = {**chosen, **{k: v for k, v in ambiguous.items() if v}}
    out["confirm"] = conf
    if conf or out["query_type"] == "out_of_scope" or ((r.has_filter or ambiguous) and not ids):
        out["focus_members"] = focus
    else:
        out["focus_members"] = ids if 0 < len(ids) <= 10 else []
    out["member_ids"] = ids
    out["ambiguous"] = {name: [member_label(store, i) for i in ids] for name, ids in ambiguous.items()}
    r.ids, r.conf, r.kept = ids, conf, kept
    return out


def table_seats(r):
    """The tobacco category and the who-fields, as the table reads them (shape.table decided the facts)."""
    out = Fields("who", r.out)
    if r.rank_side:   # a category of the other side than the ranking's measure contradicts it (shape.table)
        other = "Tobacco-control" if r.rank_side == "industry" else "Industry ties"
        out["tobacco_seat"] = [s for s in out.get("tobacco_seat") or [] if not s.startswith(other)]
    for field in r.no_data:   # a who-field the data holds no values for is never a filter (shape.table; the limit: limits.final)
        out[field] = []
    if r.evidence_holders:
        # "every MEP with tobacco evidence" read as a list of every category with records covered 163 of the 165 (28 Nov): those
        # categories together are no filter, so they go; a narrower set the reading chose stays (checked against the data's
        # categories, not the question's words: group 5, 1 Dec 2026)
        # the record categories some member holds: listing those is every holder (enums also has the legend's empty ones)
        held = getattr(r.store, "held", r.store.enums).get("tobacco_seat") or []
        with_records = set(WITH_RECORD) & set(held)
        if with_records and with_records <= set(out.get("tobacco_seat") or []):
            out["tobacco_seat"] = []
    return out


def seats(r):
    """The tobacco category, last: after the table's grouping, as the reading has it (group 4, 1 Dec 2026: no word rules)."""
    out = Fields("who", r.out)
    g = r.whole_too_field
    if g and OWNER.get(g) == "who" and out.get(g):
        out[g] = []   # "how many have strong ties, and how many were searched in all": the grouping gives both; its own filter left one row (h-num-02)
    described = set(r.who_ids or [])   # members a description found (committees, posts): a group the category narrows
    if any(i not in described for i in out.get("member_ids") or []) and out.get("tobacco_seat") and not out.get("listed_ref"):
        # a named MEP's tobacco category is the answer, never a filter: "Does Erika Musterfrau have ties to the tobacco industry?" set
        # tobacco_seat = strong + some, which removed Musterfrau herself ("No MEPs match", 27 Nov). The panel's own tick still applies.
        # Only for MEPs named or discussed: "Italian MEPs with strong ties on the Public Health committee" lost "strong ties" and
        # listed every Italian on it (c-brief-02, 3 Dec 2026)
        out["tobacco_seat"] = []
    return out


def population(r):
    """The router chooses a prior population; code validates the reference and binds its exact members."""
    from .. import populations

    out = Fields("who", r.out)
    request, choices = populations.context(r.history)
    ref = out.get("population_ref")
    if not request:
        return out
    if ref is None and not out.get("population_protocol"):
        return out   # recordings and stub readings from before the reference protocol
    if ref == "new":
        ids = list(dict.fromkeys([*r.written.values(), *getattr(r, "who_ids", [])]))
        out.update(population_ids=None, member_ids=ids, listed_ref=None, list_missing=False, focus_kept=False)
        out["focus_members"] = ids if len(ids) <= 10 else []
        if (out.get("confirm") or {}).get("kind") == "focus":
            out["confirm"] = None
        r.ids = ids
        return out
    choice = choices.get(ref) if isinstance(ref, str) else None
    if choice is None or any(mid not in r.store.by_id for mid in choice["ids"]):
        out["population_error"] = "I couldn't resolve the earlier population for this part. Please retry this question."
        out["population_ids"] = []
        return out
    ids = list(dict.fromkeys(choice["ids"]))
    if r.written:
        explicit = set(r.written.values())
        ids = list(dict.fromkeys(ids + list(explicit))) if out["query_type"] == "compare" else [mid for mid in ids if mid in explicit]
    if out.get("posts") or out.get("committees"):
        described = set(getattr(r, "who_ids", []))
        ids = [mid for mid in ids if mid in described]
    out.update(population_ids=ids, member_ids=ids, listed_ref=None, list_missing=False, focus_kept=False)
    out["focus_members"] = ids if len(ids) <= 10 else []
    if not r.written:
        if (out.get("confirm") or {}).get("kind") == "focus":
            out["confirm"] = None
        if not out.get("ambiguous"):
            out["member_names"] = []
    r.ids = ids
    return out
