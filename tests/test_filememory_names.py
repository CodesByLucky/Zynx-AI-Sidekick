"""File memory P0: the query normaliser, synonyms, kind words and secret names. Pure functions, no files. """
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filememory import names  # noqa: E402


def alts(q: names.Query) -> list[set[tuple[str, ...]]]:
    return [set(g) for g in q.groups]


def test_send_me_my_resume_drops_filler_and_expands_synonyms():
    q = names.parse("send me my resume please")
    assert q.tokens == ("resume",)
    assert q.ext is None and q.kind is None and q.raw == "send me my resume please"
    (group,) = alts(q)
    assert {("cv",), ("resume",), ("curriculum", "vitae"), ("biodata",)} <= group


@pytest.mark.parametrize("a,b", [("marksheet", "transcript"), ("mark sheet", "grade card"), ("result", "scorecard"),
                                 ("bill", "invoice"), ("invoice", "receipt"), ("offer letter", "appointment letter"),
                                 ("certificate", "diploma"), ("aadhaar", "aadhar"), ("aadhar card", "uid"),
                                 ("pan card", "pancard"), ("cv", "biodata"), ("curriculum vitae", "resume"),
                                 ("payslip", "salary slip"), ("passport", "visa"), ("tax return", "itr")])
def test_synonyms_share_a_group(a, b):
    qa, qb = names.parse(a), names.parse(b)
    assert qa.groups and qb.groups and qa.groups == qb.groups, (a, b)


def test_plurals_meet_singulars_and_accents_fold():
    assert names.parse("resumes").groups == names.parse("Résumé").groups == names.parse("resume").groups
    assert names.parse("marksheets").groups == names.parse("marksheet").groups
    assert names.name_tokens("Résumé_Final.pdf") == ["resume", "final"]


def test_phrase_synonym_matches_longest_phrase_and_keeps_other_words():
    q = names.parse("my curriculum vitae for google")
    assert len(q.groups) == 2
    assert names.group_matches(q.groups[0], ["john", "curriculum", "vitae"])
    assert names.group_matches(q.groups[0], ["cv"])
    assert q.tokens == ("curriculum", "vitae", "google")


def test_kind_words_become_extensions_and_leave_the_tokens():
    q = names.parse("my budget spreadsheet")
    assert q.kind == "spreadsheet" and q.tokens == ("budget",)
    assert {"xlsx", "csv"} <= q.exts
    assert names.parse("quarterly slides").exts >= {"pptx", "ppt"}
    assert names.parse("some document").kind == "document"
    assert "pdf" in names.parse("some document").exts


def test_extension_word_and_argument():
    q = names.parse("tax pdf")
    assert q.ext == "pdf" and q.tokens == ("tax",) and q.exts == {"pdf"}
    assert names.parse("tax", ext=".PDF").ext == "pdf"
    assert names.parse("tax pdf", ext="docx").ext == "docx"                 # the argument wins
    only = names.parse("", ext="pdf")
    assert only.ext == "pdf" and not only.groups and not only.empty
    assert names.parse("").empty and names.parse("send me the").empty


def test_photo_and_screenshot_words_only_point_at_image_extensions():
    photo = names.parse("a photo of my passport")
    assert photo.kind == "photo" and photo.exts <= names.IMAGE_EXT and "jpg" in photo.exts
    assert photo.tokens == ("passport",)
    shot = names.parse("latest screenshot")
    assert shot.kind == "screenshot" and "png" in shot.exts
    assert shot.tokens == ("screenshot",)                                    # still a name word: "Screenshot 2025.png"
    assert names.kind_of_ext("png") == "image" and names.kind_of_ext("pdf") == "doc"
    assert names.kind_of_ext("py") == "code" and names.kind_of_ext("zip") == "archive"
    assert names.kind_of_ext("mp4") == "media" and names.kind_of_ext("xyz") == "other"


def test_stopwords_are_removed():
    q = names.parse("please find the file about kubernetes that I downloaded")
    assert q.tokens == ("kubernete",) or q.tokens == ("kubernetes",)         # only the topic word is left
    assert len(q.tokens) == 1


def test_name_tokens_split_separators_camel_case_and_extension():
    assert names.name_tokens("CV_2023.pdf") == ["cv", "2023"]
    assert names.name_tokens("MyResume-final.docx") == ["my", "resume", "final"]
    assert names.name_tokens("my.report.v2.xlsx") == ["my", "report", "v2"]
    assert names.name_tokens("noext") == ["noext"]
    assert names.ext_of("a.PDF") == "pdf" and names.ext_of(".env") == "" and names.ext_of("x.pdf.") == "pdf"


def test_name_matching_rules():
    cv = names.parse("resume").groups[0]
    assert names.group_matches(cv, names.name_tokens("CV.pdf"))
    assert names.group_matches(cv, names.name_tokens("Jane_Curriculum_Vitae.pdf"))
    assert not names.group_matches(cv, names.name_tokens("cvs_receipts.pdf"))            # short words match whole words only
    cyber = names.parse("cyber").groups[0]
    assert names.group_matches(cyber, names.name_tokens("cybersecurity_notes.txt"))      # 4+ letters match inside a word
    assert names.group_matches(names.parse("resume").groups[0], names.name_tokens("resume2023.pdf"))
    groups = names.parse("cybersecurity resume").groups
    assert names.count_groups(groups, names.name_tokens("CV.pdf")) == 1
    assert names.count_groups(groups, names.name_tokens("cybersecurity_cv.pdf")) == 2


@pytest.mark.parametrize("word,name,expected", [
    ("word", "my_passwords.txt", False), ("word", "Bank_password_list.docx", False), ("word", "word_list.txt", True),
    ("word", "Words.txt", True), ("word", "Wordpress_notes.md", True), ("port", "Passport_Details.pdf", False),
    ("port", "Port_scan.txt", True), ("security", "Cybersecurity_Basics.pdf", False), ("cyber", "Cybersecurity_Basics.pdf", True),
    ("pass", "passwords.txt", True), ("cv", "cvs_receipts.pdf", False), ("cv", "CV_2023.pdf", True),
    ("marksheet", "Marksheets_2024.pdf", True), ("mark", "Marksheet.pdf", True), ("sheet", "Marksheet.pdf", False),
])
def test_a_long_query_word_meets_the_start_of_a_name_word_never_the_middle(word, name, expected):
    toks = names.name_tokens(name)
    assert names._tok_match(names.tokenize(word)[0], toks) is expected, (word, name, toks)


def test_word_document_is_a_file_type_not_a_search_word():
    for text in ("word document", "Word Documents", "word file", "word files", "word doc", "word docs", "docx",
                 "ms word", "microsoft word", "a Word document please"):
        q = names.parse(text)
        assert q.types == names.WORD_TYPE_EXTS == {"doc", "docx"}, text
        assert q.groups == () and q.tokens == () and q.kind is None and q.ext is None and not q.empty, text
        assert q.exts == {"doc", "docx"}
    q = names.parse("my word document about budgets")
    assert q.tokens == ("budget",) and q.types == {"doc", "docx"}
    q = names.parse("ms word file budget")
    assert q.tokens == ("budget",) and q.types == {"doc", "docx"}


def test_a_bare_word_or_doc_is_not_the_word_type():
    q = names.parse("word")
    assert q.tokens == ("word",) and not q.types
    assert names.parse("word count").tokens == ("word", "count") and not names.parse("word count").types
    q = names.parse("send me the doc about my internship")
    assert q.kind == "document" and not q.types and q.tokens == ("internship",)         # "doc" is any document ("doc" == "docs")
    assert names.parse("docs").kind == "document" and not names.parse("docs").types
    assert names.parse("ms").tokens == ("ms",)


def test_an_explicit_extension_wins_over_the_word_type():
    assert names.parse("word document", ext="pdf").types == frozenset() and names.parse("word document", ext="pdf").ext == "pdf"
    q = names.parse("word document pdf")
    assert q.ext == "pdf" and q.types == frozenset()
    assert names.parse("pdf").ext == "pdf" and names.parse("docx").ext is None
    capped = names.cap_query("docx " + " ".join(f"w{i}" for i in range(20)))
    assert "docx" in capped and len(names.parse(capped).tokens) == names.MAX_QUERY_TERMS     # the type word is not counted


@pytest.mark.parametrize("text,folder,rest", [
    ("invoice in downloads", "downloads", "invoice"),
    ("invoice in Downloads", "downloads", "invoice"),
    ("INVOICE IN MY DOWNLOADS", "downloads", "INVOICE"),
    ("from my downloads", "downloads", ""),
    ("cv from the documents folder", "documents", "cv"),
    ("under my documents", "documents", ""),
    ("my notes in documents please", "documents", "my notes please"),
    ("in downloads, the invoice", "downloads", ", the invoice"),
    ("the invoice inside my download folder", "downloads", "the invoice"),
    ("the report within our Documents directory", "documents", "the report"),
    ("documents in downloads", "downloads", "documents"),
])
def test_a_preposition_and_a_folder_name_is_a_folder_restriction(text, folder, rest):
    got_folder, got_rest = names.split_folder(text)
    assert got_folder == folder and " ".join(got_rest.split()) == " ".join(rest.split()), text
    assert names.parse(text).folder == folder


@pytest.mark.parametrize("text", [
    "my documents list", "documents", "downloads", "send me my documents", "the downloads page", "download manager",
    "documents_2024.pdf", "invoice in downloads_old", "notes about documents", "on my downloads", "in documents-backup",
    "cv in desktop", "in the Jobs folder", "downloaded invoice",
])
def test_the_folder_words_without_a_preposition_before_them_stay_search_words(text):
    assert names.split_folder(text) == (None, text)
    assert names.parse(text).folder is None


def test_the_folder_words_leave_the_search_terms_and_the_rest_is_parsed_as_usual():
    q = names.parse("my documents list")
    assert q.folder is None and q.kind == "document" and q.tokens == ("list",)          # "documents" is still the kind word
    q = names.parse("find the invoice in my downloads")
    assert q.folder == "downloads" and q.tokens == ("invoice",) and len(q.groups) == 1
    assert q.raw == "find the invoice" and names.parse("find the invoice").raw == "find the invoice"   # (raw is what is meant)
    q = names.parse("pdf invoice from downloads")
    assert q.folder == "downloads" and q.ext == "pdf" and q.tokens == ("invoice",)
    q = names.parse("documents in documents")
    assert q.folder == "documents" and q.kind == "document" and q.tokens == ()
    assert names.parse("from my downloads").empty is False and names.parse("in downloads").groups == ()
    assert names.parse("send me the").empty                                              # filler alone is still empty


def test_alias_key_ignores_order_and_filler():
    assert names.alias_key(names.parse("the cyber cv")) == names.alias_key(names.parse("cv cyber please"))
    assert names.alias_key(names.parse("pdf")) == ""


@pytest.mark.parametrize("name", [".env", ".env.local", "prod.env", "server.pem", "my.key", "cert.pfx", "vault.kdbx",
                                  "id_rsa", "id_rsa.pub", "id_ed25519", "putty.ppk", "work.ovpn", "my_password.txt",
                                  "Passwords.xlsx", "client_secret.json", "credentials.csv", "github token.txt",
                                  "private key backup.txt", "private_key.pdf", "API_KEY.txt"])
def test_secret_looking_names(name):
    assert names.secret_name(name)


@pytest.mark.parametrize("name", ["CV.pdf", "resume.docx", "notes.txt", "environment.md", "monkey.jpg", "report 2025.pdf",
                                  "keyboard.txt", "turkey recipe.pdf"])
def test_ordinary_names_are_not_secret(name):
    assert not names.secret_name(name)


def test_synonym_table_has_no_stopwords_inside_alternatives():
    # a phrase containing a stopword could never be matched from a query (stopwords are removed first)
    for alt in names._PHRASES:
        assert not any(t in names.STOPWORDS for t in alt), alt


def test_parse_is_fast_and_does_no_io(monkeypatch):
    import builtins

    monkeypatch.setattr(builtins, "open", lambda *a, **k: (_ for _ in ()).throw(AssertionError("I/O in names.parse")))
    for _ in range(200):
        names.parse("send me my cybersecurity resume pdf please")
