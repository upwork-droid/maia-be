"""What MAIA is about that is not data: the European Parliament's names, its vocabulary and its language rules, read from
app/country/eu.json (MAIA_COUNTRY=eu, the default; jp.json is KAI's, kept for reference). Instruction texts use <<tokens>>
filled by fill().
"""
import json
import os
import re

CODE = os.environ.get("MAIA_COUNTRY", "eu").lower()   # eu.json (jp.json: KAI's, kept for reference)
C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "country", f"{CODE}.json"), encoding="utf-8"))

INST, LANG = C["institution"], C["language"]


def and_list(items):
    """["LinkedIn", "X", "Facebook"] -> "LinkedIn, X and Facebook"."""
    items = list(items)
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else "".join(items)


TOKENS = {
    "country": INST["country"], "country_adj": INST["country_adj"], "chamber": INST["chamber"],
    "chamber_of_country": INST["chamber_of_country"], "legislature": INST["legislature"], "legislature_adj": INST["legislature_adj"],
    "members": str(INST["members"]), "analysed_members": str(INST["analysed_members"]), "year": str(INST["year"]), "last_election": INST["last_election"],
    "language": LANG["name"], "original_label": LANG["original_label"],
    "searched_members": str(INST["searched_members"]), "searched_countries": ", ".join(INST["searched_countries"]),
    "own_post_platforms": and_list(INST.get("own_post_platforms", [])),   # (= shared.OWN_POST_WORDS)
    "data_never_holds": "; ".join(INST.get("data_never_holds") or []) or "nothing listed",
}
_TOKEN = re.compile(r"<<(\w+)>>")


def fill(text):
    """'… <<chamber_of_country>> …' -> '… the European Parliament …'. An unknown token is an error, never left in a prompt.
    (Not str.format: the instruction texts are full of JSON braces.)"""
    return _TOKEN.sub(lambda m: TOKENS[m.group(1)], text)
