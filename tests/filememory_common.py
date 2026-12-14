"""Shared fixtures and synthetic-file builders for the file-memory tests (no tests in here). 

Everything runs in a throw-away tree under tmp_path with a temporary DATA_DIR: Documents and Downloads, and the Zynx
folder INSIDE Documents (like the real one). Only synthetic files are written: a hand-made PDF, python-docx and
openpyxl files, a hand-zipped pptx. Nothing touches the real home folder, the real index or the network.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import filememory  # noqa: E402
from filememory import embed as _embed  # noqa: E402
from filememory import indexer  # noqa: E402

CANARY = "Zebra quokka canary 7731 confidential sentence about cybersecurity"


class FMTree:
    def __init__(self, root: Path):
        self.root = root
        self.home = root / "home"
        self.docs = self.home / "Documents"
        self.dl = self.home / "Downloads"
        self.zynx = self.docs / "AI Sidekick" / "zynx"
        self.data = self.zynx / "data"
        self.outside = root / "outside"
        for d in (self.docs, self.dl, self.zynx, self.data, self.outside):
            d.mkdir(parents=True, exist_ok=True)
        self.cfg: dict = {
            "owner_telegram_id": 4242,
            "allowed_folders": [str(self.docs), str(self.dl)],
            "filememory": {"enabled": True, "roots": [str(self.docs), str(self.dl)], "exclude": [],
                           "ac_only": True, "scan_minutes": 15},
        }

    @property
    def index_db(self) -> Path:
        return self.data / "index.db"


@pytest.fixture
def fm_tree(tmp_path, monkeypatch) -> FMTree:
    t = FMTree(tmp_path.resolve())
    monkeypatch.setattr(config, "load_config", lambda reload=False: t.cfg)
    monkeypatch.setattr(config, "ROOT", t.zynx)
    monkeypatch.setattr(config, "DATA_DIR", t.data)
    filememory.reset_for_tests()
    saved = {k: getattr(indexer.PROBES, k) for k in vars(indexer.PROBES)}
    yield t
    filememory.reset_for_tests()
    for k, v in saved.items():
        setattr(indexer.PROBES, k, v)


@pytest.fixture
def fm(fm_tree):
    return filememory.get()


def all_clear_gate() -> bool:
    return True


# ------------------------------------------------------------------ synthetic files

def write(p: Path, text: str | None = None) -> Path:
    """Write a small text file. The default text is the file name, so two files never become exact copies by accident."""
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(p.name if text is None else text, encoding="utf-8")
    return p


def _pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(path: Path, pages: list) -> Path:
    """A valid one-font PDF with a text stream per page (a page is a string or a list of lines)."""
    n = len(pages)
    objs: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>",
                         ("<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(f"{4 + 2 * i} 0 R" for i in range(n)), n)).encode(),
                         b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, page in enumerate(pages):
        lines = page if isinstance(page, list) else [page]
        stream = "BT /F1 12 Tf 72 720 Td 14 TL " + " ".join(f"({_pdf_escape(line)}) Tj T*" for line in lines) + " ET"
        objs.append(("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R "
                     "/Resources << /Font << /F1 3 0 R >> >> >>" % (5 + 2 * i)).encode())
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream".encode())
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offsets:
        out += f"{o:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


def make_docx(path: Path, paragraphs: list[str], table: list[list[str]] | None = None) -> Path:
    import docx

    path.parent.mkdir(parents=True, exist_ok=True)
    d = docx.Document()
    for t in paragraphs:
        d.add_paragraph(t)
    if table:
        tb = d.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, val in enumerate(row):
                tb.cell(r, c).text = val
    d.save(str(path))
    return path


_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
_P = "http://schemas.openxmlformats.org/presentationml/2006/main"


def make_pptx(path: Path, slides: list[str], notes: list[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    def part(root: str, text: str) -> str:
        return (f'<?xml version="1.0" encoding="UTF-8"?><p:{root} xmlns:a="{_A}" xmlns:p="{_P}"><p:cSld><p:spTree>'
                f"<p:sp><p:txBody><a:p><a:r><a:t>{escape(text)}</a:t></a:r></a:p></p:txBody></p:sp>"
                f"</p:spTree></p:cSld></p:{root}>")

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        for i, text in enumerate(slides, 1):
            z.writestr(f"ppt/slides/slide{i}.xml", part("sld", text))
        for i, text in enumerate(notes or [], 1):
            z.writestr(f"ppt/notesSlides/notesSlide{i}.xml", part("notes", text))
    return path


def make_xlsx(path: Path, rows: list[list], sheet: str = "Sheet1") -> Path:
    from openpyxl import Workbook

    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = sheet
    for r in rows:
        ws.append(r)
    wb.save(str(path))
    return path


def index_everything(mem, seconds: float = 60.0):
    """Scan and index in the foreground (the gate is not consulted), until nothing is left."""
    return mem.index_now(seconds)


# ------------------------------------------------------------------ P2: meaning ()

REAL_MODEL_DIR = Path(config.DATA_DIR) / "models" / "embed"       # the owner's downloaded model; tests only ever read it
HAVE_REAL_MODEL = _embed.model_files_exist(REAL_MODEL_DIR) and _embed._have_packages()
needs_model = pytest.mark.skipif(
    not HAVE_REAL_MODEL,
    reason="the embedding model is not downloaded (run scripts/get_embedder.py) or onnxruntime/tokenizers are missing")

# words that "mean the same" land on the same axis in the fake embedder; every other word gets its own hashed axis
FAKE_CONCEPTS: dict[str, tuple[str, ...]] = {
    "job-start": ("internship", "intern", "trainee", "traineeship", "placement", "stipend", "joining"),
    "grades": ("grade", "grades", "marks", "cgpa", "sgpa", "result", "semester"),
    "money-home": ("rent", "rental", "lease", "tenant", "landlord", "flat", "apartment"),
    "security": ("cybersecurity", "hacking", "hacker", "pentest", "siem", "soc", "threat"),
    "web": ("website", "react", "javascript", "frontend", "css", "html"),
}


class FakeEmbedder:
    """A deterministic stand-in for ``filememory.embed.Embedder``: no model, no download, no onnxruntime.

    Each word becomes one axis of a 384-dim space (words listed in ``FAKE_CONCEPTS`` share an axis and count double, which
    is how a query can match a text with no word in common); a text is the normalised sum of its words, stopwords
    dropped. It records how it was used.
    """

    dim = 384
    model_id = "fake-test-1"

    def __init__(self, concepts: dict | None = None, available: bool = True, concept_weight: float = 2.0) -> None:
        from filememory import names

        self.concepts = {t: g for g, ws in (concepts or FAKE_CONCEPTS).items() for w in ws for t in names.tokenize(w)}
        self.concept_weight = concept_weight
        self._available = available
        self.loaded = False
        self.loads = 0
        self.unloads = 0
        self.calls: list[tuple[int, bool]] = []          # (number of texts, is_query)
        self.fail_next = 0                               # make the next N calls raise

    def available(self) -> bool:
        return self._available

    def _axis(self, word: str) -> int:
        import zlib

        key = self.concepts.get(word, word)
        return zlib.crc32(key.encode()) % self.dim

    def embed(self, texts, is_query: bool = False):
        import numpy as np
        from filememory import names

        if not self._available:
            raise _embed.EmbedUnavailable("fake: not available")
        if self.fail_next > 0:
            self.fail_next -= 1
            raise RuntimeError("fake embedder failure")
        if not self.loaded:
            self.loaded = True
            self.loads += 1
        self.calls.append((len(texts), is_query))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in names.tokenize(t, camel=True):
                if w in names.STOPWORDS:
                    continue
                out[i, self._axis(w)] += self.concept_weight if w in self.concepts else 1.0
            if not out[i].any():
                out[i, 0] = 1.0
            out[i] /= np.linalg.norm(out[i])
        return out

    def unload(self) -> None:
        if self.loaded:
            self.unloads += 1
        self.loaded = False


@pytest.fixture
def fm_sem(fm_tree):
    """A FileMemory whose embedder is the fake one (so meaning search works offline and instantly)."""
    mem = filememory.get()
    mem.embedder = FakeEmbedder()
    return mem
