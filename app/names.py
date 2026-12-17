"""Indexes and literal name mentions. Identity comes from the member list, not AI spelling or capitalization."""
import collections
import difflib
import re
import unicodedata

from .country import CODE


WORDS = re.compile(r"[A-Za-zÀ-ž]+(?:['’][A-Za-zÀ-ž]+)*")
NAME_LEADS = {'about', 'compare', 'with', 'versus', 'vs', 'and', 'or', 'by', 'than'}
CONTEXT_WORDS = NAME_LEADS | {
    'what', 'who', 'which', 'when', 'where', 'why', 'how', 'tell', 'me', 'please', 'the', 'a', 'an',
    'this', 'that', 'these', 'those', 'his', 'her', 'their', 'of', 'for', 'on', 'in', 'to', 'do', 'does',
    'did', 'is', 'are', 'was', 'were', 'has', 'have', 'had', 'can', 'could', 'would', 'should', 'will',
    'prime', 'minister', 'pm', 'former', 'president', 'mr', 'mrs', 'ms', 'dr', 'member', 'representative',
    'facebook', 'instagram', 'youtube', 'twitter', 'comments', 'commenters', 'say', 'says', 'said',
}


def clean_name(value):
    """Remove a copied bilingual hint, including an unclosed parenthesis, and normalize Unicode."""
    value = unicodedata.normalize('NFKC', value or '').strip()
    return re.sub(r'\s*\([^)]*\)?\s*$', '', value).strip()


def name_key(value):
    """Case/spacing/apostrophe independent; common long-vowel romanizations share a key."""
    value = unicodedata.normalize('NFKC', clean_name(value)).casefold().replace('ō', 'o').replace('ū', 'u')
    if not re.search(r'[\u3040-\u30ff\u3400-\u9fff]', value):   # Latin names: accents don't count ("Muller Peña" = MÜLLER PEÑA);
        # Japanese keeps its exact characters (a dakuten changes the name)
        value = ''.join(c for c in unicodedata.normalize('NFD', value) if not unicodedata.combining(c)).replace('ł', 'l').replace('ø', 'o').replace('ß', 'ss')
    value = re.sub(r"['’]s$", '', value)
    value = re.sub(r"[\s\-'’]", '', value)
    if CODE != 'jp':   # the long-vowel spellings are romanized Japanese (Ōno = Ohno = Oono); in Europe "Toom" is not "Tom"
        return value
    return re.sub(r'oo|ou|oh(?![aeiou])', 'o', value).replace('uu', 'u')


# a surname of several words or parts ("MUSTER FRAU", "VAN DER MUSTER", "MUSTER-BEISPIEL"): each part also names the member, as
# people write it ("Frau", "Muster"). Not the particles, and not a part that is an everyday word or a place: those only count when
# the router copied them as a name (lookup), never when read from the question by themselves (27 Nov: a surname meant only the
# member whose WHOLE surname it is, and was answered without asking; three MEPs have it)
SURNAME_PARTICLES = {"van", "den", "der", "de", "von", "di", "da", "del", "della", "la", "le", "du", "dos", "das", "do", "el",
                     "al", "ter", "ten", "zu", "af", "op", "y", "i", "e", "lo", "mac", "st", "saint"}
NOT_BARE = {"white", "peter", "lima", "pisa", "parte", "amor", "campo", "valle", "sierra", "paz", "hoz", "muro", "vera", "ros", "mon"}


def surname_parts(surname):
    """The parts of a surname of several words that name the member on their own (as written)."""
    words = [w for w in re.split(r"[\s\-]+", surname or "") if w]
    return [w for w in words if w.lower() not in SURNAME_PARTICLES and len(w) >= 3] if len(words) > 1 else []


NAME_LEADS = {name_key(w) for w in NAME_LEADS}
CONTEXT_WORDS = {name_key(w) for w in CONTEXT_WORDS}


class NameIndex:
    def __init__(self, members, not_names=()):
        # words that are never a bare or near-spelled name (the country's place words: "German MEPs" was read as an MEP whose surname
        # is one letter off, 0.92 alike, 30 Nov); a full name still matches exactly
        self.not_names = {name_key(w) for w in not_names}
        self.full, self.parts, self.surnames = (collections.defaultdict(list) for _ in range(3))
        self.given = set()
        self.japanese = {}
        self.ja_surnames = set()
        for m in members:
            mid = m['member_id']
            for spelling in (m['name_en'], m['name_ja'], m['surname_en']+' '+m['given_en']):
                self.full[name_key(spelling)].append(mid)
            for spelling in (m['surname_en'], m['surname_ja'], m['given_en'], m['given_ja']):
                if spelling:
                    self.parts[name_key(spelling)].append(mid)
            if m['surname_en']:
                self.surnames[name_key(m['surname_en'])].append(mid)
            for word in m.get('given_words') or ():   # a first name of two words: people write the first ("Juan" for Juan Fernando)
                self.parts[name_key(word)].append(mid)
            for part in m.get('surname_parts') or ():
                self.parts[name_key(part)].append(mid)
                if part.lower() not in NOT_BARE:
                    self.surnames[name_key(part)].append(mid)
            # a name written shorter than the data has it, with the first name: a surname of several words by one or some of them
            # ("Erika Muster" or "Erika Frau" for Erika MUSTER FRAU, "Erika van der Muster"), a first name of two words by its first
            # ("Erika Muster" for Erika Maria MUSTER). 16 Dec 2026: "Jaume Asens" was asked about as "which member?" with one
            # candidate; 74 MEPs have a surname of several words, 44 of them Spanish, usually called by the first. A full spelling
            # like any other: when it fits two members, both are listed and the user is asked, as for every full name
            words = m.get('surname_words') or []
            surnames = {' '.join(words)} | ({' '.join(words[:k]) for k in range(1, len(words))} | set(m.get('surname_parts') or ())
                                            if len(words) > 1 else set())
            for given in {m['given_en'], *(m.get('given_words') or [])[:1]} - {''}:
                for sur in surnames - {''}:
                    self.full[name_key(given + ' ' + sur)].append(mid)
            self.given.add(name_key(m['given_en']))
            if m['name_ja']:
                self.japanese[m['name_ja']] = mid
            if len(m['surname_ja']) >= 2:
                self.ja_surnames.add(m['surname_ja'])
        for lookup in (self.full, self.parts, self.surnames):
            for key in lookup:
                lookup[key] = list(dict.fromkeys(lookup[key]))
        self.japanese_patterns = [re.compile(r'\s*'.join(re.escape(p) for p in spelling.split())) for spelling in self.japanese]
        ending = r'[\u3400-\u9fff\u3040-\u30ffー]{0,8}?(?=さん|氏|議員|について|は|が|の|を|と|[?？、,。\s]|$)'
        self.surname_patterns = [(surname, re.compile(re.escape(surname)+ending)) for surname in self.ja_surnames]

    def possible_topic(self, text, raw):
        """A bare surname before an unclassified content word may name a place/company."""
        if re.search(r"['’]s$", raw, re.I):
            return False
        hit = re.search(re.escape(raw), text, re.I)
        after = WORDS.match(text[hit.end():].lstrip()) if hit else None
        return bool(after and name_key(after.group()) not in CONTEXT_WORDS)

    def mentions(self, text, supplied=()):
        """Return every actual mention, in question order: {spelling: whole-name?}.

        Scan the entire member list even if the model returned only some names. Model strings are used only when literally
        present or to locate a likely misspelling in the user's words. Adjacent names separated by punctuation stay separate.
        """
        text = unicodedata.normalize('NFKC', text or '')
        tokens = list(WORDS.finditer(text))
        keys = [name_key(t.group()) for t in tokens]
        spans = []

        def add(start, end, full):
            spans.append((start, end, full))

        def preceding_given(i):
            if not i or text[tokens[i-1].end():tokens[i].start()].strip():
                return i
            previous = keys[i-1]
            if previous in CONTEXT_WORDS or previous in self.surnames or re.search(r"['’]s$", tokens[i-1].group(), re.I):
                return i
            if previous in self.given or i == 1 or keys[i-2] in NAME_LEADS:
                return i-1
            return i

        for i in range(len(tokens)):
            for end in range(i+2, min(i+4, len(tokens))+1):
                raw = text[tokens[i].start():tokens[end-1].end()]
                gaps = [text[tokens[j].end():tokens[j+1].start()] for j in range(i,end-1)]
                if all(re.fullmatch(r'[\s-]+', g) for g in gaps) and name_key(raw) in self.full:
                    add(tokens[i].start(),tokens[end-1].end(),True)
        for pattern in self.japanese_patterns:
            for hit in pattern.finditer(text):
                add(*hit.span(),True)
        for raw in supplied or ():
            raw = clean_name(raw)
            if not raw:
                continue
            pattern = re.escape(raw).replace(r'\ ',r'\s+')
            if WORDS.fullmatch(raw) or (raw[:1].isascii() and raw[-1:].isascii()):
                pattern = r'(?<!\w)'+pattern+r'(?!\w)'
            for hit in re.finditer(pattern,text,re.I):
                add(*hit.span(),len(WORDS.findall(raw)) > 1 or name_key(raw) in self.full)
        supplied_surnames = {name_key(clean_name(n).split()[-1]) for n in supplied or () if clean_name(n)}
        for i,key in enumerate(keys):
            if key in self.not_names or (key.endswith('s') and key[:-1] in self.not_names):
                continue
            if key in self.surnames:
                first = preceding_given(i)
                add(tokens[first].start(),tokens[i].end(),first != i)
            elif key.endswith('s') and len(self.surnames.get(key[:-1], ())) > 1:
                add(tokens[i].start(),tokens[i].end(),False)   # "the two Bays": a shared surname in the plural, read here, not left to the router
            elif len(key) >= 4 and key not in CONTEXT_WORDS:
                candidates = supplied_surnames if supplied_surnames else set()
                if i == 0 or keys[i-1] in NAME_LEADS or (i > 0 and keys[i-1] in self.given):
                    candidates = candidates | set(self.surnames)
                if any(difflib.SequenceMatcher(None,key,s).ratio() >= .84 for s in candidates):
                    first = preceding_given(i)
                    add(tokens[first].start(),tokens[i].end(),first != i)
        for surname, pattern in self.surname_patterns:
            for hit in pattern.finditer(text):
                raw = hit.group()
                add(*hit.span(),raw != surname)

        # Keep the longest overlapping phrase ("Keizo Obuchi", not a second bare "Obuchi").
        chosen = []
        for start,end,full in sorted(set(spans),key=lambda s:(-(s[1]-s[0]),s[0])):
            if not any(start < b and end > a for a,b,_ in chosen):
                chosen.append((start,end,full))
        return {text[a:b]:full for a,b,full in sorted(chosen)}
