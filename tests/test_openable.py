"""openable.py: the one allow-list for opening and downloading files (REVIEW H2, ROADMAP N5). """
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import openable  # noqa: E402

SAFE_TO_OPEN = ["a.pdf", "a.txt", "a.md", "a.csv", "a.docx", "a.xlsx", "a.pptx", "a.doc", "a.xls", "a.ppt", "a.rtf",
                "a.odt", "a.png", "a.jpg", "a.jpeg", "a.gif", "a.webp", "a.mp3", "a.wav", "a.flac", "a.mp4", "a.mkv",
                "a.mov", "a.zip", "a.7z", "A.PDF", "Report Final.DocX", "x.tar.gz"]

# every one of these did run something, or would, on this PC (py.exe, Office add-ins, macros, installers...)
NEVER = ["x.pyc", "x.pyo", "x.pyzw", "x.pyw", "x.py", "y.xlam", "y.xla", "y.ppam", "y.docm", "y.dotm", "y.xlsm",
         "y.pptm", "y.xlsb", "z.msu", "z.msi", "z.msp", "z.exe", "z.com", "z.scr", "z.bat", "z.cmd", "z.ps1",
         "z.vbs", "z.js", "z.jse", "z.wsf", "z.hta", "z.lnk", "z.url", "z.reg", "z.dll", "z.cpl", "z.jar", "z.iso",
         "z.vhdx", "z.appx", "z.msix", "z.inf", "z.rdp", "z.theme", "z.cab", "z.chm", "z.one",
         "page.html", "page.htm", "image.svg", "data.xml", "noext", ".pdf", ""]


@pytest.mark.parametrize("name", SAFE_TO_OPEN)
def test_documents_images_media_and_archives_may_be_opened(name):
    assert openable.can_open(Path("C:/Users/x/Downloads") / name) == (True, "")


@pytest.mark.parametrize("name", [n for n in NEVER if n])
def test_programs_scripts_installers_macros_and_unknown_types_are_refused(name):
    ok, why = openable.can_open(Path("C:/Users/x/Downloads") / name)
    assert ok is False and why
    assert "run" in why or "no type" in why or "recognise" in why or "I only open" in why


def test_the_lists_are_consistent():
    assert not openable.OPENABLE_EXT & openable.BLOCKED_EXT
    assert not openable.DOWNLOAD_EXT & openable.BLOCKED_EXT
    assert openable.OPENABLE_EXT <= openable.DOWNLOAD_EXT
    for e in (".pyc", ".xlam", ".msu", ".docm", ".xlsm", ".pptm", ".dotm", ".exe", ".ps1", ".lnk", ".html", ".svg"):
        assert e not in openable.OPENABLE_EXT and e not in openable.DOWNLOAD_EXT
    assert all(e.startswith(".") and e == e.lower() for e in openable.OPENABLE_EXT | openable.BLOCKED_EXT)


def test_extension_is_read_the_way_windows_reads_it():
    assert openable.ext_of("setup.exe ") == ".exe" and openable.ext_of("setup.exe.") == ".exe"
    assert openable.ext_of("setup.exe . .") == ".exe"
    assert openable.ext_of("A.PDF") == ".pdf" and openable.ext_of("noext") == "" and openable.ext_of(".pdf") == ""
    assert openable.ext_of("C:\\a\\b\\c.Pyc") == ".pyc" and openable.ext_of("C:/a/b/c.xlam") == ".xlam"
    # the trailing-dot / trailing-space trick does not turn a program into a document
    assert openable.can_open(Path("C:/d/notes.pyc."))[0] is False
    assert openable.can_open(Path("C:/d/notes.pyc "))[0] is False
    assert openable.can_open(Path("C:/d/notes.pdf."))[0] is True
    # a safe-looking inner name does not hide the real, last extension
    assert openable.can_open(Path("C:/d/invoice.pdf.exe"))[0] is False
    assert openable.can_open(Path("C:/d/invoice.exe.pdf"))[0] is True


def test_alternate_data_streams_are_refused():
    for p in ("C:/d/doc.txt:evil.exe", "C:/d/doc.txt::$DATA", "C:/d/doc.pdf:Zone.Identifier", "C:/d/x:y/doc.pdf"):
        ok, why = openable.can_open(p)
        assert ok is False and "stream" in why, p
    assert openable.can_download("doc.pdf:evil.exe")[0] is False
    assert openable.can_open("C:/d/doc.pdf")[0] is True                # the drive colon alone is fine
    assert openable.can_open("C:\\Users\\x\\doc.pdf")[0] is True


def test_folders_may_be_opened_even_with_an_odd_name(tmp_path):
    (tmp_path / "plain").mkdir()
    (tmp_path / "odd.exe").mkdir()                                     # a folder, so Explorer just shows it
    assert openable.can_open(tmp_path / "plain") == (True, "")
    assert openable.can_open(tmp_path / "odd.exe") == (True, "")
    f = tmp_path / "real.exe"
    f.write_bytes(b"MZ")
    assert openable.can_open(f)[0] is False


def test_can_open_accepts_strings_and_never_raises():
    assert openable.can_open("C:/Users/x/Documents/a.pdf")[0] is True
    assert openable.can_open("")[0] is False
    assert openable.can_open("\x00bad")[0] is False


@pytest.mark.parametrize("name", ["notes.pdf", "x.docx", "photo.JPG", "song.mp3", "movie.mkv", "bundle.zip", "x.7z",
                                  "book.epub", "cal.ics", "card.vcf", "data.csv"])
def test_downloads_may_be_documents_images_archives_and_media(name):
    assert openable.can_download(name) == (True, "")


@pytest.mark.parametrize("name", ["notes.pyc", "addin.xlam", "update.msu", "setup.exe", "run.bat", "run.ps1", "x.msi",
                                  "macro.docm", "book.xlsm", "deck.pptm", "page.html", "pic.svg", "disk.iso", "x.lnk",
                                  "x.js", "noext", "download", "x.pdf.exe", "x.bin", "x.dat"])
def test_downloads_refuse_everything_else(name):
    ok, why = openable.can_download(name)
    assert ok is False and "only download" in why


def test_url_blocked_looks_at_the_last_part_of_the_path_only():
    assert openable.url_blocked("/files/notes.pyc") == ".pyc"
    assert openable.url_blocked("/files/notes%2Epyc") == ".pyc"
    assert openable.url_blocked("/a.pdf/setup.exe") == ".exe"
    assert openable.url_blocked("/f/addin.xlam;jsessionid=1") == ".xlam"
    assert openable.url_blocked("/files/report.pdf") == ""
    assert openable.url_blocked("/get.php") == ""                       # a page: the server's real file name decides later
    assert openable.url_blocked("/download") == "" and openable.url_blocked("") == "" and openable.url_blocked("/") == ""
    assert openable.url_blocked("/dir.exe/report.pdf") == ""


def test_module_is_import_light_and_pure():
    text = Path(openable.__file__).read_text(encoding="utf-8")
    for word in ("subprocess", "keyring", "secrets_store", "os.system", "startfile"):
        assert word not in text, word
