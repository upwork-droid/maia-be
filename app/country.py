"""The country this chatbot is about: everything that is not data but differs per country (the institution's names, its
vocabulary, its web search, its party and tobacco-body titles, its language rules), read from app/country/<code>.json.

  KAI_COUNTRY=jp (default)  ->  app/country/jp.json

The code reads values from here instead of hard-coding them; instruction texts use <<tokens>> filled by fill(), so another
country is another JSON file, not code changes. Still Japan-specific in the code (moved later, per country): the worked examples
in the router and answer instructions (副首都, 林野火災, the party-post wording) and the tobacco-domain rules.
"""
import json
import os
import re

CODE = os.environ.get("KAI_COUNTRY", "jp").lower()
C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "country", f"{CODE}.json"), encoding="utf-8"))

INST, LANG, WEB = C["institution"], C["language"], C["web_search"]
TOKENS = {
    "country": INST["country"], "country_adj": INST["country_adj"], "chamber": INST["chamber"],
    "chamber_of_country": INST["chamber_of_country"], "legislature": INST["legislature"], "legislature_adj": INST["legislature_adj"],
    "members": str(INST["members"]), "analysed_members": str(INST["analysed_members"]), "year": str(INST["year"]), "last_election": INST["last_election"],
    "language": LANG["name"], "original_label": LANG["original_label"],
    "web_search": WEB["name"], "web_search_short": WEB["short"], "searched_members": str(WEB["searched_members"]),
}
_TOKEN = re.compile(r"<<(\w+)>>")


def fill(text):
    """'… <<chamber_of_country>> …' -> '… Japan's House of Representatives …'. An unknown token is an error, never left in a prompt.
    (Not str.format: the instruction texts are full of JSON braces.)"""
    return _TOKEN.sub(lambda m: TOKENS[m.group(1)], text)
