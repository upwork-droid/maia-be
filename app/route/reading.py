"""The router's reading of one question, passed from stage to stage (router refactor phase 2, 1 Dec 2026).

router.route() builds it from its inputs and the AI's reading, then runs the stages' steps in order (router.STEPS). Each step
returns only the fields its stage owns (OWNERS), and route() merges them into `out`, the route so far, which the later steps
read. A step that writes another stage's field raises (Fields): every decision has one owner. What crosses stages without
being a route field (the list on screen, the names found, who was decided, the table being built, ...) is kept on the Reading.
"""
import dataclasses

# the route's fields by the stage that decides them; "by" (who read the question: the AI, a stub, the fallback) is the reading's own
OWNERS = {
    "who": {"member_names", "member_ids", "listed_ref", "party", "ep_group", "member_state", "member_state_except", "ep_group_except",
            "party_except", "gender", "tobacco_seat", "tobacco_searched",
            "known_names", "pending_names", "focus_members", "confirm", "ambiguous", "who", "who_chosen", "focus_kept", "list_missing",
            "posts", "committees", "follows_member", "standalone_question"},
    "material": {"suggested_sources", "point_type", "sentiment", "platform", "own_words", "about_tobacco", "topic_keywords", "evidence_types",
                 "evidence_type", "tobacco_side", "strength", "about_earlier_answer", "explain_listed_members", "earlier_sources"},
    "shape": {"query_type", "sql_mode", "table", "change", "date_from", "date_to", "vote_files", "vote_part", "vote_position"},
    "limits": {"limits", "contradiction"},
    "asks": {"asks"},   # what the question asks, one ask per thing (route/asks.py, phase 4)
}
OWNERS["who"].update({"population_ref", "population_ids", "population_error", "population_protocol"})
OWNERS["material"].add("material_request")
# a question about ONE social-media post and the comments under it (the post deep dive, skills/post; 17 Dec 2026): what it asks
# of the post, and its link as written
OWNERS["material"].update({"about_one_post", "post_link", "earlier_post"})   # earlier_post: one the chat linked (18 Dec)
OWNER = {field: stage for stage, fields in OWNERS.items() for field in fields}


class Fields(dict):
    """One stage's fields in one step: it writes only its own (another stage's field raises), and reads the route so far."""

    def __init__(self, stage, route):
        super().__init__()
        self.stage, self.route = stage, route

    def __setitem__(self, key, value):
        if OWNER.get(key) != self.stage:
            raise KeyError(f"the {self.stage} stage wrote {key!r}, which the {OWNER.get(key, 'no')} stage decides")
        super().__setitem__(key, value)

    def __getitem__(self, key):
        return super().__getitem__(key) if dict.__contains__(self, key) else self.route[key]

    def get(self, key, default=None):
        return super().get(key, default) if dict.__contains__(self, key) else self.route.get(key, default)

    def update(self, other=(), **kw):
        for k, v in dict(other, **kw).items():
            self[k] = v


@dataclasses.dataclass
class Reading:
    # the inputs (router.route's arguments; a cleared member filter has already emptied the conversation's names)
    question: str
    history: list
    store: object
    known_names: dict
    pending_names: dict
    focus_members: list
    focus_choice: object
    has_filter: bool
    ticked_members: list
    out: dict   # the route so far: the AI's reading, then each step's fields merged in
    # facts that cross stages
    again: dict = dataclasses.field(default_factory=dict)        # the rewritten question routed once more, alone (who.read_again)
    guess_names: list = dataclasses.field(default_factory=list)  # words that might be a member's name: can only lead to a question
    back: int = 0                                                # 1 = a correction: the list before the newest one
    on_screen: list = None                                       # the member_ids of the list on screen (None: no list)
    listed: list = dataclasses.field(default_factory=list)       # the members the question takes from that list
    found: dict = dataclasses.field(default_factory=dict)        # {name as written: member_id}
    ambiguous: dict = dataclasses.field(default_factory=dict)    # {name: [member_ids it can be]}; [] = nobody
    written: dict = dataclasses.field(default_factory=dict)      # the names the user wrote (not copied from the conversation)
    focus: list = dataclasses.field(default_factory=list)        # the conversation's members
    who_ids: list = dataclasses.field(default_factory=list)      # the members the question describes (posts, committees, party)
    guesses: list = dataclasses.field(default_factory=list)
    ids: list = dataclasses.field(default_factory=list)          # who the question is about (who.decide_who)
    conf: dict = None                                            # the question to ask the user instead ("who is this about?")
    kept: bool = False                                           # stayed on the conversation's members
    evidence_words: list = dataclasses.field(default_factory=list)   # the evidence kinds as the reading wrote them
    posts_not_comments: bool = False   # a question about the members' own posts that the reading took for commenters' points
    top_posts: bool = False            # a count about posts that the posts themselves answer (shape.kind)
    refused: bool = False              # a request to do something illegal to members (limits.reading): refused, decided last
    t: dict = None                     # the facts table being built (shape)
    rank_side: str = None              # a tobacco ranking's side by its measure: "industry" / "control" (shape.table)
    no_data: list = dataclasses.field(default_factory=list)  # who-fields asked for that the data holds no values for
    evidence_holders: bool = False     # "MEPs with tobacco evidence": those who have some (shape.table)
    whole_too_field: str = None        # the field whose filter becomes the grouping ("… and how many in all")
    vote_pos: str = None               # the position a vote question asks about (for / against / abstention / did not vote)
    vote_table: bool = False           # a question about how members voted, turned into the votes table (shape.votes)
    ask: dict = None                   # the first answerable ask (asks.reading): its material and capability decide the material
                                       # and the kind of answer (material.own_posts, shape.kind, shape.votes)
    ask_materials: set = dataclasses.field(default_factory=set)   # the material of every answerable ask (limits.own_posts)
    count_ask: dict = None             # the first answerable ask, when it is a topic count (asks.reading; shape builds its table)
    who_from: str = None               # whom the first ask is about, against the conversation (asks.WHO_FROM; who.named/lists/decide)
    rest: bool = False                 # the first ask is "the rest" of a group (asks.reading)
    rest_of: list = None               # that list's member_ids, when there is one (who.lists): who = the group without them
