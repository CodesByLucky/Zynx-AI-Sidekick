"""File memory extractors: text out of pdf / docx / pptx / xlsx / txt / md / csv, caps, redaction, never raising. """
from __future__ import annotations

import builtins
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filememory import extract  # noqa: E402
from filememory_common import fm_tree, make_docx, make_pdf, make_pptx, make_xlsx, write  # noqa: E402,F401  (fixture)


def test_pdf_text_and_page_count(fm_tree):
    p = make_pdf(fm_tree.docs / "cv.pdf", [["Jane Doe", "Cybersecurity analyst"], "Second page: SOC analyst (SIEM)"])
    r = extract.extract(p)
    assert r.error is None and r.extractor == "pypdf" and r.pages == 2 and r.ver == extract.EXTRACTOR_VER
    assert "Cybersecurity analyst" in r.text and "SOC analyst (SIEM)" in r.text
    assert r.chars == len(r.text)


def test_pdf_stops_at_fifty_pages(fm_tree):
    p = make_pdf(fm_tree.docs / "long.pdf", [f"unique-token-{i:03d}" for i in range(60)])
    r = extract.extract(p)
    assert r.pages == 60 and "unique-token-049" in r.text and "unique-token-050" not in r.text


def test_docx_paragraphs_and_tables(fm_tree):
    p = make_docx(fm_tree.docs / "offer.docx", ["Offer letter", "Dear Jane, you are hired as a SOC analyst."],
                  table=[["Salary", "90000"], ["Start", "Monday"]])
    r = extract.extract(p)
    assert r.error is None and r.extractor == "zip-xml"
    assert "Offer letter" in r.text and "SOC analyst" in r.text and "Salary" in r.text and "Monday" in r.text


def test_pptx_slides_and_notes_without_a_new_package(fm_tree):
    p = make_pptx(fm_tree.docs / "deck.pptx", ["Quarterly review", "Kubernetes migration plan"], notes=["Speaker note: budget"])
    r = extract.extract(p)
    assert r.error is None and r.pages == 2
    assert "Quarterly review" in r.text and "Kubernetes migration plan" in r.text and "Speaker note: budget" in r.text


def test_xlsx_cells_with_per_sheet_cap(fm_tree, monkeypatch):
    p = make_xlsx(fm_tree.docs / "budget.xlsx", [["Item", "Cost"], ["Laptop", 65000], ["Mouse", 700]], sheet="Expenses")
    r = extract.extract(p)
    assert r.error is None and r.extractor == "openpyxl" and r.pages == 1
    assert "Expenses" in r.text and "Laptop | 65000" in r.text
    big = make_xlsx(fm_tree.docs / "big.xlsx", [[f"w{r_}c{c}" for c in range(10)] for r_ in range(500)])
    monkeypatch.setattr(extract, "MAX_CELLS", 100)
    rb = extract.extract(big)
    assert "w0c0" in rb.text and "w499c9" not in rb.text and len(rb.text) < 2000


def test_text_files_with_encoding_fallbacks(fm_tree):
    utf8 = fm_tree.docs / "u.txt"
    utf8.write_bytes("café – résumé".encode("utf-8-sig"))
    assert extract.extract(utf8).text == "café – résumé"
    cp = fm_tree.docs / "w.txt"
    cp.write_bytes("naïve café".encode("cp1252"))
    assert extract.extract(cp).text == "naïve café"
    u16 = fm_tree.docs / "x.txt"
    u16.write_bytes("hello utf sixteen".encode("utf-16"))
    assert extract.extract(u16).text == "hello utf sixteen"
    md = write(fm_tree.docs / "n.md", "# Title\n\nbody text")
    assert extract.extract(md).text == "# Title body text"
    csv = write(fm_tree.docs / "d.csv", "name,city\nAnu,Pune\n")
    assert "Anu,Pune" in extract.extract(csv).text


def test_binary_renamed_to_txt_is_refused(fm_tree):
    p = fm_tree.docs / "bin.txt"
    p.write_bytes(b"\x00\x01\x02" * 400)
    assert extract.extract(p).error == "not a text file"


@pytest.mark.parametrize("name,payload", [("broken.pdf", b"%PDF-1.4 not really"), ("broken.docx", b"not a zip"),
                                          ("broken.pptx", b"PK\x03\x04 garbage"), ("broken.xlsx", b"nope"),
                                          ("empty.pdf", b""), ("junk.docx", b"\x00" * 100)])
def test_damaged_files_give_an_error_string_and_never_raise(fm_tree, name, payload):
    p = fm_tree.docs / name
    p.write_bytes(payload)
    r = extract.extract(p)
    assert r.error and r.text == "" and r.chars == 0


def test_missing_file_unsupported_type_and_secret_name(fm_tree, monkeypatch):
    assert extract.extract(fm_tree.docs / "nope.pdf").error == "file not found"
    assert "no reader" in extract.extract(write(fm_tree.docs / "a.exe")).error
    env = write(fm_tree.docs / ".env", "API_KEY=abc")
    pw = write(fm_tree.docs / "my_password.txt", "hunter2")
    opened = []
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opened.append(str(f)), real_open(f, *a, **k))[1])
    for p in (env, pw):
        assert "secret" in extract.extract(p, p.suffix.lstrip(".") or "txt").error
    assert not [o for o in opened if o.endswith((".env", "my_password.txt"))]


def test_encrypted_pdf_is_an_error_not_a_crash(fm_tree):
    from pypdf import PdfReader, PdfWriter

    src = make_pdf(fm_tree.docs / "plain.pdf", ["secret page"])
    w = PdfWriter()
    for page in PdfReader(str(src)).pages:
        w.add_page(page)
    w.encrypt("pw")
    enc = fm_tree.docs / "locked.pdf"
    with open(enc, "wb") as f:
        w.write(f)
    r = extract.extract(enc)
    assert r.error and r.text == ""


def test_files_over_100_mb_are_skipped(fm_tree, monkeypatch):
    p = write(fm_tree.docs / "huge.txt", "hello")
    monkeypatch.setattr(extract, "MAX_FILE_BYTES", 3)
    assert extract.extract(p).error == "file over 100 MB"


def test_text_cap(fm_tree, monkeypatch):
    p = write(fm_tree.docs / "long.txt", "abc " * 5000)
    monkeypatch.setattr(extract, "MAX_TEXT", 1000)
    r = extract.extract(p)
    assert r.error is None and r.chars <= 1000


def test_zip_bomb_and_dtd_tricks_are_refused(fm_tree, monkeypatch):
    p = make_docx(fm_tree.docs / "d.docx", ["hello"])
    with monkeypatch.context() as m:
        m.setattr(extract, "MAX_UNPACKED_BYTES", 10)
        assert extract.extract(p).error == "too big once unpacked"
    assert extract.extract(p).error is None
    evil = fm_tree.docs / "evil.docx"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("word/document.xml", '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><w:document '
                   'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:t>&a;</w:t></w:p></w:document>')
    assert extract.extract(evil).error == "unsafe xml"


def test_key_shaped_strings_are_redacted_before_indexing(fm_tree):
    groq = "gsk_" + "A1b2C3d4E5f6G7h8I9j0"
    openai = "sk-" + "abcdefghijklmnop12345"
    gh = "ghp_" + "a" * 24
    aws = "AKIA" + "ABCDEFGHIJKLMNOP"
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.abc123def456"
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu\n-----END RSA PRIVATE KEY-----"
    p = write(fm_tree.docs / "notes.txt", f"Intro. groq {groq} and {openai} and {gh} and {aws}.\n{jwt}\n{pem}\nOutro words.")
    r = extract.extract(p)
    for secret in (groq, openai, gh, aws, jwt, "MIIBOgIBAAJBAKj34Gkx", "BEGIN RSA PRIVATE KEY"):
        assert secret not in r.text, secret
    assert "Intro." in r.text and "Outro words." in r.text and "[redacted]" in r.text


def test_prepare_collapses_whitespace_and_control_characters():
    assert extract.prepare("a\x00b \n\n  c\t\x07d") == "a b c d"


def test_chunking_rules():
    assert extract.chunk_text("") == [] and extract.chunk_text("short text")[0].text == "short text"
    words = " ".join(f"w{i:04d}" for i in range(1000))                # 6,999 characters
    chunks = extract.chunk_text(words)
    assert 8 <= len(chunks) <= extract.MAX_CHUNKS
    assert all(len(c.text) <= extract.CHUNK_CHARS for c in chunks)
    assert [c.ord for c in chunks] == list(range(len(chunks)))
    for a, b in zip(chunks, chunks[1:]):
        assert b.start > a.start and b.start < a.end                  # they overlap and always move forward
        assert a.end - b.start <= extract.CHUNK_OVERLAP + 10
    assert all(not c.text.startswith(" ") and not c.text.endswith(" ") for c in chunks)
    huge = extract.chunk_text("word " * 100_000)
    assert len(huge) == extract.MAX_CHUNKS


def test_extraction_runs_in_steps_and_stops_at_the_deadline(fm_tree):
    p = make_pdf(fm_tree.docs / "many.pdf", [f"page number {i}" for i in range(12)])
    ticks = iter(range(10_000))
    ex = extract.Extraction(p, clock=lambda: next(ticks))
    steps = 0
    while not ex.step(deadline=next(ticks) + 3):                     # a "budget" of about 3 clock ticks
        steps += 1
        assert steps < 100
    assert steps >= 2                                                # several small steps, not one big one
    r = ex.result()
    assert r.error is None and "page number 11" in r.text and r.pages == 12


def test_extract_never_raises_even_for_odd_input(fm_tree):
    assert extract.extract(fm_tree.docs, "pdf").error                # a folder
    assert extract.extract("", "txt").error
    assert extract.extract(fm_tree.docs / "x.txt", None).error
