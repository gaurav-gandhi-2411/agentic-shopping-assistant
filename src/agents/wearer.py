"""Who the clothes are for, from the relatives and roles a message names (English and Hinglish).

A named person is the wearer unless the message only uses them to say whose event it is ("my brother's wedding"),
who somebody else is ("the groom's father"), who comes along ("with my husband") or who has an opinion
("my husband says"). When two people of different genders are left and neither is marked with "for", "ke liye" or
"needs", the answer is None: guessing would hide half the catalogue. Standard library only, like intent_parser.
"""

from __future__ import annotations

import re

_IN_LAW = r"(?:[\s-]in[\s-]?laws?)?"
_MEN = (
    rf"father{_IN_LAW}|dad{_IN_LAW}|daddy|papa(?:\s?ji)?|pita\s?ji|husband|pati|boyfriend|"
    rf"brother{_IN_LAW}|brothers|bhaiya|bhai(?:\s(?:ji|sahab))?|sons?{_IN_LAW}|beta|bete|damaad|jija(?:\s?ji)?|jiju|"
    r"devar|jeth(?:\s?ji)?|sasur(?:\s?ji)?|uncle|chacha(?:\s?ji)?|mama\s?ji|mama(?=\s(?:ke\sliye|ko)\b)|"
    r"mausa(?:\s?ji)?|(?:ph|f)ufa(?:\s?ji)?|grandfather|grandpa|dada\s?ji|dada(?=\s(?:ke\sliye|ko)\b)|"
    r"nana\s?ji|nana(?=\s(?:ke\sliye|ko)\b)|nephew|bhatija|bhanja|grooms?m[ae]n|best\sman|groom|dulh[ae]"
)
_WOMEN = (
    rf"mother{_IN_LAW}|mom{_IN_LAW}|mum{_IN_LAW}|mumm?y|mumma|maa|mata\s?ji|wife|patni|biwi|girlfriend|"
    rf"sister{_IN_LAW}|sisters|didi|be?he?n|daughters?{_IN_LAW}|beti|bahu|bhabhi(?:\s?ji)?|nanad|"
    r"saas|saasu?\smaa|aunt|aunt(?:y|ie)(?:\s?ji)?|chachi(?:\s?ji)?|mami(?:\s?ji)?|mausi(?:\s?ji)?|maasi|bua(?:\s?ji)?|"
    r"grandmother|grandma|dadi(?:\s?(?:ji|maa))?|nani(?:\s?(?:ji|maa))?|niece|bhatiji|bhanji|bridesmaids?|bride|dulhan"
)
_ANYONE = r"friends?|family|cousins?|siblings?|relatives?|parents?|dost|guests?|side(?!\sprofile)"
_PERSON_RE = re.compile(rf"\b(?:(?P<men>{_MEN})|(?P<women>{_WOMEN}))\b", re.IGNORECASE)
_COUPLE = {"groom", "bride", "dulha", "dulhe", "dulhan"}

_EVENT = (
    r"wedding|marriage|shaa?di|engagement|sagai|reception|anniversary|sangeet|meh[ae]?ndi|haldi|roka|tilak|cocktail|birthday|party|function|ceremony|day|puja|pooja"
)
_OWN = r"(?:'s|’s|s'|\s(?:ki|ke|ka))"
_BETWEEN = r"(?:(?:best|big|own|upcoming|younger|elder|badi|bade|chhoti|chhote|cousin)\s)?"
_IS_WHOSE_PERSON_RE = re.compile(rf"{_OWN}\s{_BETWEEN}(?:{_MEN}|{_WOMEN}|{_ANYONE})\b", re.IGNORECASE)
_IS_WHOSE_EVENT_RE = re.compile(rf"{_OWN}\s{_BETWEEN}(?:{_EVENT})\b", re.IGNORECASE)
# "My brother wedding": without "'s" it can be either. He is the wearer in "outfit for dad engagement", but not in
# "something to wear to my brother wedding" or "what should i wear for my sister engagement".
_BARE_EVENT_RE = re.compile(rf"\s{_BETWEEN}(?:{_EVENT})\b", re.IGNORECASE)
_I_WEAR_IT_RE = re.compile(
    r"\b(?:i\s?am|i['’]m|im|i\swear|(?:should|can|could|shall|do|will)\si|to\swear|wear\s(?:to|for)|pehe?nu?n?)\b",
    re.IGNORECASE,
)
_SIDE_RE = re.compile(r"\sside\b(?!\sprofile)", re.IGNORECASE)
_HAS_OPINION_RE = re.compile(
    r"\s(?:says?|said|thinks?|loves?|likes?|hates?|told|wants\sme|is\sgetting\smarried)\b", re.IGNORECASE
)
_OF_THE_RE = re.compile(r"\bof\s(?:the\s)?$", re.IGNORECASE)
_ALONG_RE = re.compile(r"\b(?:with|and|aur|&)\s(?:my|mere|meri)?\s?$", re.IGNORECASE)
_SELF_ALONG_RE = re.compile(r"\b(?:me|i|main)\s(?:and|aur|&)\s(?:my|mere|meri)?\s?$", re.IGNORECASE)

_FOR_BEFORE_RE = re.compile(r"\bfor\s(?:(?:my|the|our|a|an|his|her|cousin|dear|elder|younger|little)\s){0,3}$", re.IGNORECASE)
_FOR_AFTER_RE = re.compile(r"\s(?:ji\s)?(?:ke\sliye|ko|needs?|wants?\s(?!me\b)|ko\schahiye)\b", re.IGNORECASE)
_MY_BEFORE_RE = re.compile(r"\b(?:my|mere|meri|cousin|for|the)\s$", re.IGNORECASE)

# Also used to call somebody ("bhai, show me ..."), so they need a sign that a person is meant.
_ALSO_AN_ADDRESS = re.compile(r"bhai|bhaiya|didi|be?he?n|beta|aunt(?:y|ie)|uncle", re.IGNORECASE)


def wearer_gender(text: str) -> str | None:
    """ "men", "women", or None when no wearer is named or two of different genders are."""
    text = " ".join(text.split())
    named: set[str] = set()
    marked: set[str] = set()
    for m in _PERSON_RE.finditer(text):
        word, before, after = m.group(0).lower(), text[: m.start()], text[m.end() :]
        gender = "men" if m.group("men") else "women"
        is_marked = bool(_FOR_BEFORE_RE.search(before) or _FOR_AFTER_RE.match(after))
        if word in ("son", "father", "mother") and re.match(r"\sof\s(?!the\b)", after):
            continue
        if _IS_WHOSE_PERSON_RE.match(after) or _SIDE_RE.match(after) or _OF_THE_RE.search(before):
            continue
        if word not in _COUPLE:
            if _IS_WHOSE_EVENT_RE.match(after):
                continue
            if _BARE_EVENT_RE.match(after) and (not is_marked or _I_WEAR_IT_RE.search(text)):
                continue
        if _HAS_OPINION_RE.match(after) or _SELF_ALONG_RE.search(before):
            continue
        if re.search(r"\bwith\s(?:my|the|mere|meri)?\s?$|\b(?:and|aur|&)\s(?:his|her|their)\s$", before):
            continue
        if _ALSO_AN_ADDRESS.fullmatch(word) and not (is_marked or _MY_BEFORE_RE.search(before)):
            continue
        named.add(gender)
        if is_marked or (marked and _ALONG_RE.search(before)):
            marked.add(gender)
    found = marked or named
    return next(iter(found)) if len(found) == 1 else None


_KID = (
    r"(?:kids?|child(?:ren)?|bach?ch(?:[aei]|on?|e?y)n?|bachon|toddlers?|infants?|babies|(?:little|small)\s(?:girl|boy)s?|"
    r"flower\sgirls?|ring\sbearers?)"
)
_KIDS_WEAR = (
    r"wear|cloth(?:es|ing)|outfits?|dress(?:es)?|kapd[ae]|kurtas?|lehengas?|ethnic|fashion|section|collection|"
    r"sherwanis?|suits?|size[sd]?"
)
_CHILD_OF = r"son|daughter|beta|bete|beti|boy|girl|nephew|niece|kid|child"
_AGE = r"(?:[1-9]|1[0-3])[\s-](?:years?|yrs?|saal)[\s-](?:olds?|ka|ki|ke)"
_EVENT_FOR_ADULTS = r"(?:'s|’s|s'|’)?\s(?:first\s)?(?:birthday|party|school|function|wedding|annual|day)\b"
# A child's age stands after "for" or before "ke liye", and never before a garment: "my 3 year old lehenga" is a lehenga.
_FOR_KIDS_RE = re.compile(
    rf"\bfor\s(?:(?:my|the|our|a|an|two|small|young)\s){{0,3}}{_KID}\b(?!{_EVENT_FOR_ADULTS})"
    rf"|\b{_KID}(?:'s|’s|')?\s(?:(?!(?:day|need|want|show|suggest|give|with)\b)\w+\s)?(?:{_KIDS_WEAR})\b"
    rf"|\b{_KID}\s(?:ke\sliye|ko)\b"
    rf"|\bfor\s(?:(?:my|the|our|a|an)\s)?{_AGE}(?:\s(?:{_CHILD_OF})\b|(?=\s?(?:$|[,.;?!])))"
    rf"|\b{_AGE}\s(?:(?:{_CHILD_OF})\s)?(?:ke\sliye|ko)\b"
    rf"|\b{_AGE}\s(?:{_CHILD_OF})(?:'s|’s)?\s(?:{_KIDS_WEAR})\b",
    re.IGNORECASE,
)
# The kids' answer shows no products, so it is given only when every word belongs to a plain request for a child.
# One other word ("is", "these", "wrong", "saree", "teachers", "bhi") may mean a complaint, a refusal or an adult, and the
# message is then searched as before. Lists of such words were tried first and always missed some.
_CLOTHES = frozenset(
    "wear clothes clothing outfit outfits dress dresses kapda kapde kapdey kurta kurtas kurti pyjama pyjamas pajama pajamas"
    " lehenga lehengas choli sherwani sherwanis suit suits set sets shirt shirts tshirt tshirts jeans top tops frock frocks"
    " gown gowns skirt skirts jacket jackets dhoti dupatta shoes footwear".split()
)
_PLAIN_WORDS = _CLOTHES | frozenset(
    # asking
    "a an the my our i me we want wants need needs show find get give suggest buy looking please pls plz can you do have got"
    " some something any anything nice good new best latest for in of with to under below upto around about within budget rs inr"
    " rupees k than less only hi hello hey options ideas mujhe mere meri mera apne ke ka ki ko liye chahiye chaiye dikhao dikha"
    " dikhaiye do batao koi kuch accha acchi achha achhi"
    # the child
    " year years yr yrs saal old son sons daughter daughters beta bete beti boy boys girl girls nephew niece bhatija bhatiji"
    " bhanja bhanji little small young two age aged s size sized sizes"
    # kinds of clothes; no saree, which only adults wear
    " t night look complete trendy stylish beautiful affordable cheap ethnic traditional western indian casual formal"
    " festive festival party fashion section collection"
    # occasion and look
    " wedding shaadi marriage birthday first sangeet mehendi mehndi haldi reception engagement function school diwali holi eid"
    " navratri garba rakhi puja pooja christmas summer winter day occasion red blue green yellow pink white black orange purple"
    " maroon gold golden silver grey gray brown beige navy cream peach cotton silk colour color colours colors light dark"
    " printed embroidered simple cute comfortable comfy soft bright pastel colourful colorful funky heavy light lightweight"
    " what which sell there here send kya chhote chhoti winters raksha bandhan ganesh chaturthi expensive design designs style styles it be hai sindhi punjabi bengali gujarati marathi rajasthani tamil south north".split()
)
_ALSO_FINE_RE = re.compile(rf"\balso\sin\b|\bplus\ssizes?\b|\bnot\stoo\s\w+|\b{_KID}\b", re.IGNORECASE)
_SECOND_REQUEST_RE = re.compile(
    rf"\bi\s(?:have|can\swear|wear)\b|\b(?:for|and|aur|&)\s(?:me|us|i)\b|\bme\s(?:and|aur|&)\s|\b(?:and|aur|&)\s(?:\w+\s){{0,3}}{_KID}\b", re.IGNORECASE
)


def for_kids_only(text: str) -> bool:
    """True when the message is a plain request for a child's clothes and nothing else.

    A wrong "no" to an adult costs more than adult clothes for a child, which is what this message got before.
    """
    text = " ".join(text.split())
    if not _FOR_KIDS_RE.search(text) or _SECOND_REQUEST_RE.search(text):
        return False
    rest = re.findall(r"[^\W\d_]+", _ALSO_FINE_RE.sub(" ", text).lower())
    if not all(w in _PLAIN_WORDS or w == "and" for w in rest):
        return False
    # "Kids clothes, i want a lehenga": two garments apart from each other are two subjects. "Kurta and pyjama" is one.
    words = [w for w in re.findall(r"[^\W\d_]+|[,.;?!]", text.lower()) if w not in ("and", "aur")]
    return sum(w in _CLOTHES and (i == 0 or words[i - 1] not in _CLOTHES) for i, w in enumerate(words)) <= 1


KIDS_ANSWER = (
    "I can't help with kids' wear yet. "
    "I can find outfits for the grown-ups: tell me who it's for and the occasion."
)
