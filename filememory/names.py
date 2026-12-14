"""File memory P0: turn "send me my resume" into search terms. Pure functions, no I/O, nothing heavy imported.

A query becomes ``Query(tokens, ext, kind, raw)`` plus ``groups``: one group per idea in the request, each group a
list of alternatives (synonyms). "resume" is one group {resume, cv, curriculum vitae, biodata}; a file satisfies the
group when its name (or, once indexed, its text) holds any alternative. Words are lightly stemmed (plural s) on both
sides so "marksheets" meets "marksheet". A query word of 4+ letters also meets the START of a longer name word ("cyber"
opens "cybersecurity"), never the middle: "word" is not in "passwords".

Besides the words, a request can name a type ("pdf", "spreadsheet", "word document", "docx") and a folder ("in my
downloads"); both are taken out of the search words (see ``Query.ext/types/kind`` and ``split_folder``).
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Optional, Sequence

Alt = tuple[str, ...]          # words that must all be present
Group = tuple[Alt, ...]        # any one alternative satisfies the group

# ------------------------------------------------------------------ small text helpers

_SPLIT = re.compile(r"[^0-9a-z]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def fold(text: str) -> str:
    """Strip accents ("Résumé" -> "Resume")."""
    if text.isascii():
        return text
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def stem(t: str) -> str:
    """The lightest stemmer that still joins singular and plural. Both sides use it, so it only has to be stable."""
    n = len(t)
    if n > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if n > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def tokenize(text: str, camel: bool = True) -> list[str]:
    """Stemmed lower-case words. ``MyResume_final-2023`` -> my, resume, final, 2023."""
    text = fold(text or "")
    if camel:
        text = _CAMEL.sub(" ", text)
    return [stem(t) for t in _SPLIT.split(text.lower()) if t]


def ext_of(name: str) -> str:
    """Extension as Windows sees it (trailing dots and spaces are ignored), lower case, no dot."""
    n = name.rstrip(" .")
    i = n.rfind(".")
    return n[i + 1:].lower() if 0 < i < len(n) - 1 else ""


def name_tokens(filename: str) -> list[str]:
    """Words of a file name without its extension."""
    n = filename.rstrip(" .")
    e = ext_of(n)
    return tokenize(n[: -(len(e) + 1)] if e else n)


# ------------------------------------------------------------------ extension and kind tables

DOC_EXT = frozenset("pdf doc docx ppt pptx xls xlsx txt md csv tsv rtf odt ods odp".split())
IMAGE_EXT = frozenset("jpg jpeg png gif bmp webp heic heif tif tiff svg ico raw dng".split())
CODE_EXT = frozenset("py js ts jsx tsx java c cc cpp h hpp cs go rs rb php swift kt kts scala lua r sql sh bat ps1 "
                     "html htm css scss json yaml yml toml ini cfg xml ipynb".split())
ARCHIVE_EXT = frozenset("zip rar 7z tar gz tgz bz2 xz iso cab bundle".split())
MEDIA_EXT = frozenset("mp3 mp4 m4a wav flac aac ogg wma mkv avi mov wmv webm m4v".split())


def kind_of_ext(ext: str) -> str:
    """doc | image | code | archive | media | other (images are listed by name only, never opened)."""
    if ext in DOC_EXT:
        return "doc"
    if ext in IMAGE_EXT:
        return "image"
    if ext in CODE_EXT:
        return "code"
    if ext in ARCHIVE_EXT:
        return "archive"
    if ext in MEDIA_EXT:
        return "media"
    return "other"


# kind word -> extensions. photo / screenshot only ever filter by name and extension.
KIND_EXTS: dict[str, tuple[str, ...]] = {
    "document": ("pdf", "docx", "doc", "txt", "md", "rtf", "odt"),
    "spreadsheet": ("xlsx", "xls", "csv", "ods", "tsv"),
    "presentation": ("pptx", "ppt", "odp"),
    "photo": tuple(sorted(IMAGE_EXT - {"svg", "ico"})),
    "screenshot": ("png", "jpg", "jpeg", "bmp"),
}

# ------------------------------------------------------------------ secret-looking names (never opened)

_SECRET_EXT = frozenset("pem key pfx p12 kdbx ppk ovpn jks keystore".split())
_SECRET_PREFIX = ("id_rsa", "id_dsa", "id_ecdsa", "id_ed25519")
_SECRET_WORDS = re.compile(r"password|passwd|secret|credential|token|private[ _-]?key|apikey|api[ _-]key")


def secret_name(name: str) -> bool:
    """True for names that look like they hold a secret. Such a file is catalogued by name and never read."""
    low = name.lower().rstrip(" .")
    if low == ".env" or low.startswith(".env.") or low.endswith(".env"):
        return True
    if ext_of(low) in _SECRET_EXT or low.startswith(_SECRET_PREFIX):
        return True
    return bool(_SECRET_WORDS.search(low))


def secret_path(path: str, roots: Sequence[str] = ()) -> bool:
    """True if the file's NAME or any FOLDER between its root and it looks like it holds secrets ("passwords/notes.txt").

    Such a file is catalogued by name only and never opened, hashed, read for a snippet or embedded. The folders above the
    root (the owner's profile, say) do not count, and the root itself does not either. A path under none of ``roots`` is
    judged by its file name alone (it is not searchable anyway)."""
    p = os.path.normpath(str(path))
    if secret_name(os.path.basename(p)):
        return True
    np_ = os.path.normcase(p)
    for r in roots:
        nr = os.path.normcase(os.path.normpath(str(r))).rstrip(os.sep)
        if nr and np_.startswith(nr + os.sep):
            below = p[len(nr) + 1:]
            if any(secret_name(part) for part in below.split(os.sep)[:-1] if part):
                return True
    return False


# ------------------------------------------------------------------ vocabulary

STOPWORDS = frozenset(stem(w) for w in """
a an the and or but of for to in on at by with from into onto about regarding related containing contains mentioning
mentions mention send sent sending forward share give show fetch bring get got find finding found search locate look
looking open where which what whose who that this these those there here is are was were be been am do does did can could
would will shall should may might need needs want wants like have has had please pls plz kindly me my mine our ours your
yours you i we it its them their some any all one file files folder latest last recent newest new current downloaded
saved stored called named name also just again thing stuff
""".split())

_KIND_WORDS: dict[str, str] = {stem(w): k for k, ws in {
    "document": "document documents doc docs",
    "spreadsheet": "spreadsheet spreadsheets excel workbook",
    "presentation": "presentation presentations slide slides powerpoint deck",
    "photo": "photo photos picture pictures image images pic pics selfie",
    "screenshot": "screenshot screenshots",
}.items() for w in ws.split()}

_EXT_WORDS: dict[str, str] = {w: w for w in
                              "pdf xlsx xls csv pptx ppt txt zip png jpg jpeg gif mp3 mp4".split()}

# "word document", "word file", "ms word", "docx": the Word types. They filter like an extension word does, but to TWO
# extensions (old .doc and .docx), which the single ``Query.ext`` cannot say, so they live in ``Query.types``. A bare
# "word" (or "doc", which people also say for any document: "the doc about my internship" is a PDF) is not a type word.
WORD_TYPE_EXTS: frozenset[str] = frozenset({"doc", "docx"})
_WORD_AFTER = frozenset({"document", "doc", "file", "docx"})       # (stemmed) words that make a "word" before them a type
_WORD_BEFORE = frozenset({"microsoft", "ms"})

# "invoice in downloads", "from my documents": only after a preposition and only these two folder names (a subfolder
# name is an ordinary search word). "my documents list" has no preposition before it, so "documents" stays a kind word.
_FOLDER_PHRASE = re.compile(
    r"\b(?:in|from|under|inside|within)\s+(?:(?:my|the|our|your)\s+)?(?P<f>downloads|documents|download\s+folder|document\s+folder)"
    r"(?![-\w])(?:\s+(?:folder|directory)\b)?", re.IGNORECASE)

# Equivalent ways to say one thing. The first entry is only a label. Multi-word entries match as a phrase.
_SYNONYM_SETS: tuple[tuple[str, ...], ...] = (
    ("resume", "cv", "curriculum vitae", "biodata", "bio data"),
    ("marksheet", "mark sheet", "marks memo", "transcript", "grade card", "gradecard", "grade sheet",
     "grade report", "report card", "result", "scorecard", "score card"),
    ("bill", "invoice", "receipt"),
    ("offer letter", "appointment letter", "joining letter", "job offer"),
    ("certificate", "certification", "diploma", "cert"),
    ("aadhaar", "aadhar", "adhar", "uid", "uidai", "aadhaar card", "aadhar card", "adhar card", "uid card"),
    ("pan card", "pancard", "pan", "permanent account number"),
    ("passport", "visa"),
    ("driving licence", "driving license", "driver licence", "driver license", "dl"),
    ("id card", "identity card", "identification", "id proof"),
    ("tax return", "itr", "income tax return", "form 16", "form16"),
    ("payslip", "pay slip", "salary slip", "pay stub", "salary statement", "paystub"),
    ("bank statement", "account statement", "passbook"),
    ("agreement", "contract", "lease", "rent agreement", "rental agreement", "tenancy"),
    ("insurance", "policy"),
    ("ticket", "boarding pass", "e ticket", "eticket", "itinerary"),
    ("thesis", "dissertation", "project report"),
    ("cover letter", "motivation letter", "sop"),
    ("recommendation letter", "reference letter", "lor"),
    ("admit card", "hall ticket", "admission ticket"),
    ("syllabus", "course outline"),
    ("budget", "expenses", "expense report"),
    ("minutes", "meeting notes"),
)


def _build_synonyms() -> tuple[dict[Alt, int], list[Group]]:
    index: dict[Alt, int] = {}
    groups: list[Group] = []
    for gi, names in enumerate(_SYNONYM_SETS):
        alts: list[Alt] = []
        for phrase in names:
            alt = tuple(tokenize(phrase))
            if alt and alt not in alts:
                alts.append(alt)
                index.setdefault(alt, gi)          # the first group that claims a phrase keeps it
        groups.append(tuple(alts))
    return index, groups


_PHRASES, _GROUPS = _build_synonyms()
_MAX_PHRASE = max(len(a) for a in _PHRASES)


# ------------------------------------------------------------------ the parsed query

@dataclass(frozen=True)
class Query:
    tokens: tuple[str, ...]          # the meaningful words, stemmed, stopwords and kind words removed
    ext: Optional[str]               # an explicit extension ("pdf"), from the argument or the words
    kind: Optional[str]              # a kind word's name: document, spreadsheet, presentation, photo, screenshot
    raw: str
    groups: tuple[Group, ...] = ()   # one per idea; see the module docstring
    types: frozenset[str] = frozenset()   # several extensions asked for by one word ("word document" = doc + docx)
    folder: Optional[str] = None     # "downloads" / "documents" when the words said "in my downloads" (see ``split_folder``)

    @property
    def exts(self) -> frozenset[str]:
        """Extensions the request points at: the explicit one, else the type word's, else those of the kind word."""
        if self.ext:
            return frozenset({self.ext})
        if self.types:
            return self.types
        return frozenset(KIND_EXTS.get(self.kind or "", ()))

    @property
    def empty(self) -> bool:
        return not self.groups and not self.ext and not self.kind and not self.types and not self.folder


def split_folder(text: str) -> tuple[Optional[str], str]:
    """("downloads" | "documents" | None, the text without that phrase): "invoice in my Downloads" -> ("downloads",
    "invoice"). Only a preposition (in, from, under, inside, within), an optional my/the/our/your and one of the two
    folder names count; the first phrase wins and every such phrase is removed."""
    found: list[str] = []

    def take(m: "re.Match[str]") -> str:
        found.append(m.group("f").split()[0].lower().rstrip("s") + "s")             # "download folder" -> "downloads"
        return " "

    rest = _FOLDER_PHRASE.sub(take, text or "")
    if not found:
        return None, text or ""
    return found[0], " ".join(rest.split())


def parse(text: str, ext: Optional[str] = None) -> Query:
    """Normalise a request. ``ext`` (an argument such as "pdf" or ".pdf") wins over an extension word."""
    folder, raw_text = split_folder(text or "")
    raw = (raw_text if folder else (text or "")).strip()          # (the folder words are not part of what is meant)
    kind: Optional[str] = None
    word_ext: Optional[str] = None
    word_type = False
    keep: list[str] = []
    toks = tokenize(raw_text)
    skip: set[int] = set()
    for i, t in enumerate(toks):                         # "word document" / "word file" / "ms word" / "docx": the Word types
        if t == "docx":
            word_type = True
            skip.add(i)
        elif t == "word":
            if i + 1 < len(toks) and toks[i + 1] in _WORD_AFTER:
                word_type = True
                skip.update((i, i + 1))
            if i and toks[i - 1] in _WORD_BEFORE:
                word_type = True
                skip.update((i, i - 1))
    for i, t in enumerate(toks):
        if i in skip:
            continue
        if t in _EXT_WORDS:
            word_ext = word_ext or _EXT_WORDS[t]
        elif t in _KIND_WORDS:
            kind = kind or _KIND_WORDS[t]
            if _KIND_WORDS[t] == "screenshot":
                keep.append(t)                 # also a name word: "Screenshot 2025-10-01.png"
        elif t not in STOPWORDS:
            keep.append(t)
    wanted = (ext or "").strip().lower().lstrip(".") or word_ext
    types = WORD_TYPE_EXTS if word_type and not wanted else frozenset()
    groups: list[Group] = []
    i = 0
    while i < len(keep):
        group: Optional[Group] = None
        for n in range(min(_MAX_PHRASE, len(keep) - i), 0, -1):
            gi = _PHRASES.get(tuple(keep[i:i + n]))
            if gi is not None:
                group, i = _GROUPS[gi], i + n
                break
        if group is None:
            group, i = ((keep[i],),), i + 1
        if group not in groups:
            groups.append(group)
    return Query(tuple(keep), wanted, kind, raw, tuple(groups), types, folder)


MAX_QUERY_CHARS = 200
MAX_QUERY_TERMS = 12


def cap_query(text: str, max_chars: int = MAX_QUERY_CHARS, max_terms: int = MAX_QUERY_TERMS) -> str:
    """A query short enough to search quickly: at most ``max_chars`` characters, then at most ``max_terms`` DISTINCT
    meaningful words (stop words, kind words and file-type words do not count). Cut at a whole word; what is kept is
    searched exactly as typed. A query that is already short comes back unchanged."""
    orig = text or ""
    words = orig[:max_chars].split()
    if len(orig) > max_chars and not orig[max_chars - 1].isspace() and not orig[max_chars].isspace() and len(words) > 1:
        words.pop()                                      # the character limit fell inside a word: drop the fragment
    kept: list[str] = []
    seen: set[str] = set()
    for word in words:
        new = {t for t in tokenize(word) if t not in STOPWORDS and t not in _KIND_WORDS and t not in _EXT_WORDS
               and t != "docx"} - seen
        if new and len(seen) + len(new) > max_terms:
            break                                        # the first words win; the rest is dropped
        seen |= new
        kept.append(word)
    if len(orig) <= max_chars and len(kept) == len(words):
        return orig
    return " ".join(kept)


def alias_key(q: Query) -> str:
    """Order-free key for "what the owner called it": the same words in any order give the same key."""
    return " ".join(sorted(set(q.tokens)))


# ------------------------------------------------------------------ matching a name

def _tok_match(t: str, toks: list[str]) -> bool:
    """A query word meets a whole word of the name, or (from 4 letters) the START of one: "cyber" opens "cybersecurity",
    never for "cv". Not the middle or the end: "word" is not in "passwords", "port" is not in "passport"."""
    if t in toks:
        return True
    return len(t) >= 4 and any(x.startswith(t) for x in toks)


def alt_matches(alt: Alt, toks: list[str]) -> bool:
    return all(_tok_match(t, toks) for t in alt)


def group_matches(group: Group, toks: list[str]) -> bool:
    return any(alt_matches(a, toks) for a in group)


def count_groups(groups: tuple[Group, ...], toks: list[str]) -> int:
    return sum(1 for g in groups if group_matches(g, toks))
