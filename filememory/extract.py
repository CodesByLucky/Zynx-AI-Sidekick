"""Text out of documents, with hard caps, and never an exception.

``extract(path, ext)`` is the simple call. ``Extraction`` is the same job in small steps (one PDF page, one
paragraph batch, one sheet row) so the background indexer can stop between steps and stay inside its 200 ms unit.
pypdf and openpyxl are imported inside the reader that needs them; docx and pptx are plain zip + XML (no package).

Caps: files over 100 MB are skipped, PDF text from the first 50 pages, 200 KB of text per file, xlsx 2,000 cells per
sheet, and at most 30 chunks of about 800 characters (100 overlap) are kept. A file that fails comes back with an
``error`` string (a reason or an exception class name, never file text) and the caller records it once.

Time: one PDF page is the smallest step, and pypdf cannot be interrupted inside a page (measured: a 2 MB text-dense page
takes 40 s, a 2.5 MB drawing 3 s, a normal page 1-5 ms). So a page whose content stream is over ``PAGE_CONTENT_MAX``
(128 KB, about 5,000 words of text on one page) is skipped, a file gets at most ``PDF_BUDGET_S`` of page parsing, and the
steppable ``Extraction`` hands control back after every page so the indexer can look at the clock and the gate.
"""
from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, NamedTuple, Optional

from filememory import names

log = logging.getLogger("zynx.filememory.extract")
logging.getLogger("pypdf").setLevel(logging.ERROR)     # pypdf warns about every odd PDF it meets: not worth a log line each

EXTRACTOR_VER = 2                      # bump when the text a file yields changes: the indexer re-reads lazily
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_UNPACKED_BYTES = 150 * 1024 * 1024
MAX_PAGES = 50
PAGE_CONTENT_MAX = 128 * 1024          # a page whose decoded content stream is bigger than this is not read (see above)
PDF_BUDGET_S = 20.0                    # the most time spent parsing the pages of one file
MAX_TEXT = 200 * 1024
MAX_TEXT_BYTES = 400 * 1024
MAX_CELLS = 2000
MAX_SHEETS = 20
MAX_SLIDES = 150
CHUNK_CHARS, CHUNK_OVERLAP, MAX_CHUNKS = 800, 100, 30
REDACTED = "[redacted]"
EXTRACTABLE = frozenset({"pdf", "docx", "pptx", "xlsx", "txt", "md", "csv"})


@dataclass
class Extracted:
    text: str = ""
    pages: int = 0
    chars: int = 0
    extractor: str = ""
    ver: int = EXTRACTOR_VER
    error: Optional[str] = None


class Chunk(NamedTuple):
    ord: int
    start: int            # offsets into the prepared text (what ``Extracted.text`` holds)
    end: int
    text: str


class _Skip(Exception):
    """An expected refusal with a short reason that is safe to store."""


# ------------------------------------------------------------------ redaction and cleaning

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PRIVATE_KEY_BLOCK = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)",
                                re.DOTALL)
_FALLBACK = re.compile(r"\b(?:gsk_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})")
_patterns: Optional[list[re.Pattern]] = None


def _redaction_patterns() -> list[re.Pattern]:
    """Key-shaped strings: audit's value pattern plus the clipboard filters, imported on first use."""
    global _patterns
    if _patterns is None:
        pats = [_PRIVATE_KEY_BLOCK, _FALLBACK]
        try:
            import audit
            pats.append(audit._SECRET_VALUE)
        except Exception:                                  # a missing module must not stop indexing
            log.debug("audit patterns unavailable")
        try:
            from tools import clipboard
            pats.extend(getattr(clipboard, "_API_KEY_PATTERNS", ()))
            if getattr(clipboard, "_JWT", None) is not None:
                pats.append(clipboard._JWT)
        except Exception:
            log.debug("clipboard patterns unavailable")
        _patterns = pats
    return _patterns


def redact(text: str) -> str:
    for rx in _redaction_patterns():
        text = rx.sub(REDACTED, text)
    return text


def prepare(text: str) -> str:
    """What gets indexed: control characters gone, key-shaped strings redacted, whitespace collapsed."""
    text = redact(_CONTROL.sub(" ", text))
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP, max_chunks: int = MAX_CHUNKS) -> list[Chunk]:
    """About ``size`` characters per chunk, cut at a space, ``overlap`` shared with the next one, at most ``max_chunks``."""
    out: list[Chunk] = []
    n, start = len(text), 0
    while start < n and len(out) < max_chunks:
        end = min(n, start + size)
        if end < n:
            cut = text.rfind(" ", start + size // 2, end)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            out.append(Chunk(len(out), start, end, piece))
        if end >= n:
            break
        nxt = end - overlap
        sp = text.find(" ", nxt, end)
        new_start = sp + 1 if sp != -1 else nxt
        start = new_start if new_start > start else end    # always make progress
    return out


# ------------------------------------------------------------------ readers (generators of text pieces)

def _zip_guard(path: Path) -> None:
    try:
        with zipfile.ZipFile(path) as z:
            total = sum(i.file_size for i in z.infolist())
    except zipfile.BadZipFile:
        raise _Skip("damaged file") from None
    if total > MAX_UNPACKED_BYTES:
        raise _Skip("too big once unpacked")


def _xml_pieces(zf: zipfile.ZipFile, member: str, para: str, text: str, newline: tuple[str, ...] = ()) -> Iterator[str]:
    """Text of one Office XML part, a paragraph at a time. Streams, so a huge part costs no memory."""
    with zf.open(member) as f:
        head = f.read(4096)
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:        # Office files never carry a DTD: refuse entity tricks
        raise _Skip("unsafe xml")
    buf: list[str] = []
    with zf.open(member) as f:
        for _, el in ET.iterparse(f, events=("end",)):
            tag = el.tag
            if tag == text:
                buf.append(el.text or "")
            elif tag in newline:
                buf.append(" ")
            elif tag == para:
                yield "".join(buf) + "\n"
                buf = []
                el.clear()
    if buf:
        yield "".join(buf)


def _read_pdf(path: Path, ex: "Extraction") -> Iterator[str]:
    from pypdf import PdfReader

    ex.extractor = "pypdf"
    with open(path, "rb") as f:
        reader = PdfReader(f)
        if reader.is_encrypted:
            try:
                ok = reader.decrypt("")
            except Exception:
                ok = 0
            if not ok:
                raise _Skip("encrypted")
        n = len(reader.pages)
        ex.pages = n
        started = time.monotonic()
        for i in range(min(n, MAX_PAGES)):
            if time.monotonic() - started > PDF_BUDGET_S:
                break                                      # enough time spent on this file
            try:
                page = reader.pages[i]
                t = "" if _content_size(page) > PAGE_CONTENT_MAX else (page.extract_text() or "")
            except Exception:                              # one bad page does not lose the others
                t = ""
            yield t + "\n"


def _content_size(page) -> int:
    """Decoded size of a page's content stream(s), without parsing the operators (that is the slow part). Stops counting
    once it is over the limit."""
    c = page.get("/Contents")
    total = 0
    for item in c if isinstance(c, list) else [c]:
        obj = item.get_object() if hasattr(item, "get_object") else item
        if obj is None or not hasattr(obj, "get_data"):
            continue
        try:
            raw = obj.get("/Length")
            raw = int(raw.get_object() if hasattr(raw, "get_object") else raw)
        except Exception:
            raw = 0
        if raw > 2 * PAGE_CONTENT_MAX:                    # stored size already far over the limit: no need to decode it
            return raw
        total += len(obj.get_data())
        if total > PAGE_CONTENT_MAX:
            break
    return total


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def _read_docx(path: Path, ex: "Extraction") -> Iterator[str]:
    ex.extractor = "zip-xml"
    _zip_guard(path)
    with zipfile.ZipFile(path) as zf:
        if "word/document.xml" not in zf.namelist():
            raise _Skip("not a Word file")
        yield from _xml_pieces(zf, "word/document.xml", _W + "p", _W + "t", (_W + "br", _W + "tab"))


def _numbered(names_: list[str], prefix: str) -> list[str]:
    def num(n: str) -> int:
        m = re.search(r"(\d+)\.xml$", n)
        return int(m.group(1)) if m else 0

    return sorted((n for n in names_ if n.startswith(prefix) and n.endswith(".xml")), key=num)


def _read_pptx(path: Path, ex: "Extraction") -> Iterator[str]:
    ex.extractor = "zip-xml"
    _zip_guard(path)
    with zipfile.ZipFile(path) as zf:
        members = zf.namelist()
        slides = _numbered(members, "ppt/slides/slide")
        notes = _numbered(members, "ppt/notesSlides/notesSlide")
        if not slides:
            raise _Skip("not a PowerPoint file")
        ex.pages = len(slides)
        for m in slides[:MAX_SLIDES] + notes[:MAX_SLIDES]:
            yield from _xml_pieces(zf, m, _A + "p", _A + "t", (_A + "br",))
            yield "\n"


def _read_xlsx(path: Path, ex: "Extraction") -> Iterator[str]:
    _zip_guard(path)
    from openpyxl import load_workbook

    ex.extractor = "openpyxl"
    wb = load_workbook(str(path), read_only=True, data_only=True)
    try:
        sheets = wb.worksheets
        ex.pages = len(sheets)
        for ws in sheets[:MAX_SHEETS]:
            yield f"{ws.title}\n"
            cells = scanned = 0
            for row in ws.iter_rows(values_only=True):
                vals = [str(v) for v in row if v is not None and str(v).strip()]
                scanned += len(row)
                cells += len(vals)
                if vals:
                    yield " | ".join(vals) + "\n"
                if cells >= MAX_CELLS or scanned >= MAX_CELLS * 10:     # empty padding counts, so a "huge" blank sheet ends
                    break
    finally:
        wb.close()


def _decode(data: bytes) -> str:
    """UTF-16 with a BOM, UTF-8 (a cut multi-byte character at the end is tolerated), else Windows-1252."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    for trim in (0, 1, 2, 3):
        try:
            return data[:len(data) - trim].decode("utf-8-sig")
        except UnicodeDecodeError:
            continue
    return data.decode("cp1252", errors="replace")


def _read_text(path: Path, ex: "Extraction") -> Iterator[str]:
    ex.extractor = "text"
    with open(path, "rb") as f:
        data = f.read(MAX_TEXT_BYTES + 4)
    text = _decode(data)
    if text.count("\x00") > max(8, len(text) // 100):      # a renamed binary, not text
        raise _Skip("not a text file")
    yield text


_READERS: dict[str, Callable[[Path, "Extraction"], Iterator[str]]] = {
    "pdf": _read_pdf, "docx": _read_docx, "pptx": _read_pptx, "xlsx": _read_xlsx,
    "txt": _read_text, "md": _read_text, "csv": _read_text,
}


# ------------------------------------------------------------------ the job

class Extraction:
    """One file's extraction, run in steps. ``step(deadline)`` returns True when it is finished."""

    def __init__(self, path: str | Path, ext: Optional[str] = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.path = Path(path)
        self.ext = (ext if ext is not None else names.ext_of(self.path.name)).lower().lstrip(".")
        self.pages = 0
        self.extractor = ""
        self.error: Optional[str] = None
        self.done = False
        self._parts: list[str] = []
        self._chars = 0
        self._gen: Optional[Iterator[str]] = None
        self._clock = clock
        self._result: Optional[Extracted] = None
        self._precheck()

    def _fail(self, reason: str) -> None:
        self.error, self.done = reason, True
        self._close()

    def _precheck(self) -> None:
        if names.secret_name(self.path.name):
            return self._fail("secret-looking name: not opened")
        if self.ext not in _READERS:
            return self._fail(f"no reader for .{self.ext}")
        try:
            size = self.path.stat().st_size
        except OSError:
            return self._fail("file not found")
        if size > MAX_FILE_BYTES:
            return self._fail("file over 100 MB")

    def _close(self) -> None:
        gen, self._gen = self._gen, None
        if gen is not None and hasattr(gen, "close"):
            try:
                gen.close()
            except Exception:
                pass

    def close(self) -> None:
        """Give up on this file (for a caller whose own time ran out): the reader is released, ``result()`` is not valid."""
        self.done = True
        self._close()

    def step(self, deadline: Optional[float] = None) -> bool:
        """Read pieces until the file ends, the text cap is reached or ``deadline`` (a clock value) passes."""
        if self.done:
            return True
        try:
            if self._gen is None:
                self._gen = _READERS[self.ext](self.path, self)
            for piece in self._gen:
                self._parts.append(piece)
                self._chars += len(piece)
                if self._chars >= MAX_TEXT:
                    break
                if deadline is not None and self._clock() >= deadline:
                    return False
        except _Skip as e:
            self._fail(str(e))
            return True
        except Exception as e:                             # a bad file is an error string, never a crash
            log.debug("could not read a .%s file (%s)", self.ext, type(e).__name__)
            self._fail(type(e).__name__)
            return True
        self.done = True
        self._close()
        return True

    def result(self) -> Extracted:
        if self._result is None:
            if self.error:
                self._result = Extracted(pages=self.pages, extractor=self.extractor, error=self.error)
            else:
                text = prepare("".join(self._parts))[:MAX_TEXT]
                self._result = Extracted(text, self.pages, len(text), self.extractor)
        return self._result

    def run(self) -> Extracted:
        while not self.step():
            pass
        return self.result()


def extract(path: str | Path, ext: Optional[str] = None) -> Extracted:
    """Text of a document. Never raises; ``error`` says why there is none."""
    try:
        return Extraction(path, ext).run()
    except Exception as e:                                 # belt and braces: nothing may reach the indexer thread
        return Extracted(error=type(e).__name__)
