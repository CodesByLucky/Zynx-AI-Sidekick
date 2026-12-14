"""Documents: read a PDF / Word / Excel / text file, and make a simple Word file. Light helper (PDF p.14).

``read_document`` returns the text ONLY in ``local_view`` (the local model summarises it; file contents
never go to a cloud model). The cloud only ever sees "Read notes.pdf (12 pages, 5,800 characters)".
It only reads: nothing in a document is executed, no macros, no links followed, no network.

``make_word_file`` writes a new .docx into ``Documents\\Zynx Documents`` (inside the allowed folders),
with a cleaned-up unique name, and never overwrites anything.

pypdf, python-docx and openpyxl are imported inside the function that needs them, so this module costs
almost nothing until a document is actually read.
"""
from __future__ import annotations

import logging
import re
import zipfile
from pathlib import Path

import config
from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.documents")

MAX_FILE_BYTES = 25 * 1024 * 1024            # refuse anything bigger than 25 MB
MAX_UNPACKED_BYTES = 150 * 1024 * 1024       # a .docx/.xlsx that unpacks to more than this is refused (zip bomb)
MIN_CHARS, MAX_CHARS, DEFAULT_CHARS = 200, 20000, 6000
MAX_SHEET_ROWS = 300
MAX_TITLE = 60
MAX_CONTENT = 100_000
FOLDER_NAME = "Zynx Documents"
READABLE = (".pdf", ".docx", ".xlsx", ".txt", ".md", ".csv")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_XML_BAD = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")
_RESERVED = frozenset({"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))})


# ------------------------------------------------------------------ reading

class _Unreadable(Exception):
    """A refusal with a short, user-safe reason."""


def _clean(text: str) -> str:
    return _CONTROL.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))


def _cut(text: str, limit: int) -> tuple[str, bool]:
    """Truncate to ``limit`` characters, preferring a line or word boundary near the end."""
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    for sep in ("\n", " "):
        i = cut.rfind(sep)
        if i >= int(limit * 0.9):
            cut = cut[:i]
            break
    return cut.rstrip(), True


def _zip_guard(path: Path) -> None:
    try:
        with zipfile.ZipFile(path) as z:
            total = sum(i.file_size for i in z.infolist())
    except zipfile.BadZipFile:
        raise _Unreadable("That file looks damaged, so I can't read it.") from None
    if total > MAX_UNPACKED_BYTES:
        raise _Unreadable("That file is too big once unpacked, so I won't open it.")


def _read_pdf(path: Path, limit: int) -> tuple[str, str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            if not reader.decrypt(""):
                raise _Unreadable("That PDF is password protected.")
        except _Unreadable:
            raise
        except Exception:
            raise _Unreadable("That PDF is password protected.") from None
    pages = len(reader.pages)
    parts: list[str] = []
    size = 0
    for page in reader.pages:                      # stop as soon as there is enough text
        try:
            t = _clean(page.extract_text() or "")
        except Exception:
            t = ""
        if t.strip():
            parts.append(t.strip())
            size += len(t)
        if size > limit * 1.2:
            break
    text = "\n\n".join(parts)
    return text, f"{pages} page{'s' if pages != 1 else ''}"


def _read_docx(path: Path, limit: int) -> tuple[str, str]:
    _zip_guard(path)
    import docx

    d = docx.Document(str(path))
    parts: list[str] = []
    size = 0
    for p in d.paragraphs:
        t = p.text.strip()
        if t:
            parts.append(t)
            size += len(t)
            if size > limit * 1.2:
                break
    if size <= limit:
        for table in d.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
                    size += sum(len(c) for c in cells)
            if size > limit * 1.2:
                break
    return _clean("\n".join(parts)), f"{len(d.paragraphs)} paragraphs"


def _read_xlsx(path: Path, limit: int) -> tuple[str, str]:
    _zip_guard(path)
    from openpyxl import load_workbook

    wb = load_workbook(str(path), read_only=True, data_only=True)
    try:
        ws = wb.worksheets[0] if wb.worksheets else None
        if ws is None:
            return "", "no sheets"
        lines: list[str] = []
        size = 0
        rows = 0
        for row in ws.iter_rows(values_only=True):
            cells = ["" if v is None else str(v) for v in row]
            while cells and not cells[-1]:
                cells.pop()
            if not cells:
                continue
            line = " | ".join(cells)
            lines.append(line)
            size += len(line)
            rows += 1
            if rows >= MAX_SHEET_ROWS or size > limit * 1.2:
                break
        return _clean("\n".join(lines)), f"sheet '{ws.title}', {rows} row{'s' if rows != 1 else ''}"
    finally:
        wb.close()


def _decode(data: bytes, whole: bool) -> str:
    """UTF-8 (with or without BOM), else Windows-1252. A cut multi-byte character at the end is tolerated."""
    for trim in (0, 1, 2, 3) if not whole else (0,):
        try:
            return data[:len(data) - trim].decode("utf-8-sig")
        except UnicodeDecodeError:
            continue
    return data.decode("cp1252", errors="replace")


def _read_text(path: Path, limit: int) -> tuple[str, str]:
    with open(path, "rb") as f:
        data = f.read(limit * 4 + 8)
        whole = not f.read(1)
    return _clean(_decode(data, whole)), "text file"


def _readers():
    return {".pdf": _read_pdf, ".docx": _read_docx, ".xlsx": _read_xlsx,
            ".txt": _read_text, ".md": _read_text, ".csv": _read_text}


def read_text(path: str | Path, max_chars: int = DEFAULT_CHARS) -> tuple[str, str, str, bool]:
    """(text, what, name, truncated) for a readable file. Raises _Unreadable with a user-safe reason."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in READABLE:
        raise _Unreadable(f"I can't read {ext or 'that kind of'} files. I can read PDF, Word (.docx), "
                          "Excel (.xlsx), .txt, .md and .csv.")
    try:
        st = p.stat()
    except OSError:
        raise _Unreadable("I couldn't find that file.") from None
    if not p.is_file():
        raise _Unreadable("That isn't a file.")
    if st.st_size > MAX_FILE_BYTES:
        raise _Unreadable(f"That file is {st.st_size / 1024 / 1024:.0f} MB; I only open files up to 25 MB.")
    limit = max(MIN_CHARS, min(int(max_chars), MAX_CHARS))
    try:
        text, what = _readers()[ext](p, limit)
    except _Unreadable:
        raise
    except Exception as e:
        log.warning("could not read %s (%s)", ext, type(e).__name__)
        raise _Unreadable(f"I couldn't read that {ext[1:].upper()} file ({type(e).__name__}).") from None
    text, truncated = _cut(text.strip(), limit)
    return text, what, p.name, truncated


@tool("read_document", tier=Tier.SAFE, group="documents", private=True, path_args=("path",),
      data_revealing=True, taints=True,
      params={"path": "File to read (.pdf, .docx, .xlsx, .txt, .md, .csv)", "max_chars": "Most characters to return"})
def read_document(path: str, max_chars: int = DEFAULT_CHARS) -> ToolResult:
    """Read the text of a PDF, Word, Excel or text file so it can be summarised locally."""
    try:
        text, what, name, truncated = read_text(path, max_chars)
    except _Unreadable as e:
        return ToolResult(False, str(e))
    if not text:
        return ToolResult(True, f"Read {name} ({what}) but found no text in it. It may be a scanned image.",
                          local_view="There is no readable text in that file (it may be scanned pages).")
    note = ", truncated" if truncated else ""
    cloud = f"Read {name} ({what}, {len(text):,} characters{note})."
    local = text + ("\n\n[Only the start of the document is shown.]" if truncated else "")
    return ToolResult(True, cloud, local_view=local)


# ------------------------------------------------------------------ writing

def output_dir() -> Path:
    """``Documents\\Zynx Documents`` inside the allowed Documents folder."""
    for p in config.allowed_folders():
        if p.name.casefold() == "documents":
            return p / FOLDER_NAME
    return Path.home() / "Documents" / FOLDER_NAME


def _safe_name(title: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", title or "")
    name = re.sub(r"\s+", " ", name).strip(" .")[:MAX_TITLE].strip(" .")
    if not name or name.split(".")[0].casefold() in _RESERVED:
        name = "Document"
    return name


def _add_content(doc, content: str) -> int:
    """A few plain conventions: '# ' / '## ' headings, '- ' bullets, '1. ' numbers, blank line = new paragraph."""
    paras = 0
    for raw in content.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            continue
        s = line.strip()
        if s.startswith("## "):
            doc.add_heading(s[3:].strip(), level=2)
        elif s.startswith("# "):
            doc.add_heading(s[2:].strip(), level=1)
        elif re.match(r"^[-*•] +\S", s):
            doc.add_paragraph(re.sub(r"^[-*•] +", "", s), style="List Bullet")
        elif re.match(r"^\d{1,3}[.)] +\S", s):
            doc.add_paragraph(re.sub(r"^\d{1,3}[.)] +", "", s), style="List Number")
        else:
            doc.add_paragraph(s)
        paras += 1
    return paras


def _write_unique(folder: Path, stem: str, data: bytes) -> Path:
    """Create ``stem.docx`` (or ``stem (2).docx`` ...) exclusively: an existing file is never touched."""
    for n in range(1, 1000):
        path = folder / (f"{stem}.docx" if n == 1 else f"{stem} ({n}).docx")
        try:
            with open(path, "xb") as f:
                f.write(data)
            return path
        except FileExistsError:
            continue
    raise OSError("too many files with that name")


@tool("make_word_file", tier=Tier.SAFE, group="documents", private=True, mutates_files=True,
      params={"title": "Title, also used for the file name", "content": "The text. '# ' = heading, '- ' = bullet"})
def make_word_file(title: str, content: str) -> ToolResult:
    """Create a new Word (.docx) file from some text in Documents\\Zynx Documents."""
    import io

    title = _XML_BAD.sub("", re.sub(r"\s+", " ", title or "")).strip()[:200]
    body = _XML_BAD.sub("", (content or "").replace("\r\n", "\n").replace("\r", "\n"))[:MAX_CONTENT]
    if not body.strip():
        return ToolResult(False, "What should the Word file say?")
    folder = output_dir()
    roots = [Path(r) for r in config.allowed_folders()]
    try:
        inside = any(folder.resolve().is_relative_to(r) for r in roots) and not folder.resolve().is_relative_to(Path(config.ROOT).resolve())
    except OSError:
        inside = False
    if not inside:
        return ToolResult(False, "I can't save there: the Zynx Documents folder isn't inside an allowed folder.")
    folder.mkdir(parents=True, exist_ok=True)
    import docx

    doc = docx.Document()
    if title:
        doc.add_heading(title, level=0)
    paras = _add_content(doc, body)
    buf = io.BytesIO()
    doc.save(buf)
    path = _write_unique(folder, _safe_name(title or body.split("\n", 1)[0]), buf.getvalue())
    shown = f"{folder.parent.name}\\{folder.name}\\{path.name}"
    return ToolResult(True, f"Created {path.name} in {folder.parent.name}\\{folder.name} ({paras} paragraphs).",
                      local_view=f"Created the Word file {shown}")
