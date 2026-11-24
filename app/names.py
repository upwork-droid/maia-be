"""Indexes and literal name mentions. Identity comes from the member list, not AI spelling or capitalization."""
import collections
import difflib
import re
import unicodedata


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
    value = re.sub(r"['’]s$", '', value)
    value = re.sub(r"[\s\-'’]", '', value)
    return re.sub(r'oo|ou|oh(?![aeiou])', 'o', value).replace('uu', 'u')


NAME_LEADS = {name_key(w) for w in NAME_LEADS}
CONTEXT_WORDS = {name_key(w) for w in CONTEXT_WORDS}


class NameIndex:
    def __init__(self, members):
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
            if key in self.surnames:
                first = preceding_given(i)
                add(tokens[first].start(),tokens[i].end(),first != i)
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
