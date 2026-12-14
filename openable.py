"""One shared allow-list of file types Zynx will open or download (REVIEW H2, ROADMAP N5).

Why an allow-list: a deny-list of "things that run" always misses one. On this PC ``assoc`` maps ``.pyc`` to
``py.exe``, ``.xlam`` loads an Office add-in, ``.docm`` carries macros and ``.msu`` installs an update, and none of
them was on the old list. So the rule is now the other way round: only the types below are opened in their default
app (``open_file``) or saved from the web (``browser_download``). Anything else gets "open it yourself if you trust
it". Folders may be opened (Explorer just shows them).

Pure functions, no I/O except ``Path.is_dir()`` in ``can_open``; safe to import from any tool module.
"""
from __future__ import annotations

from pathlib import Path, PureWindowsPath
from typing import Union
from urllib.parse import unquote

# ------------------------------------------------------------------ the lists

_DOCUMENTS = (".pdf", ".txt", ".md", ".markdown", ".csv", ".tsv", ".log", ".json", ".rtf", ".epub",
              ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".odt", ".ods", ".odp")
_IMAGES = (".png", ".jpg", ".jpeg", ".jfif", ".gif", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".heif", ".ico")
_AUDIO = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma")
_VIDEO = (".mp4", ".m4v", ".mkv", ".avi", ".mov", ".wmv", ".webm", ".mpg", ".mpeg", ".3gp")
_ARCHIVES = (".zip", ".7z", ".rar", ".tar", ".gz", ".tgz", ".bz2", ".xz")

# Safe to open in the default app. No macro Office formats, no web pages or SVG (they can carry script), no
# executables, scripts or installers, no shortcuts.
OPENABLE_EXT: frozenset[str] = frozenset(_DOCUMENTS + _IMAGES + _AUDIO + _VIDEO + _ARCHIVES)

# Safe to save from the web. Opening is a separate decision (open_file still applies OPENABLE_EXT), so a few
# harmless data formats that nothing should auto-open can be downloaded but not opened.
DOWNLOAD_EXT: frozenset[str] = OPENABLE_EXT | frozenset({".mobi", ".ics", ".vcf"})

# Never opened and never downloaded: programs, scripts, installers, add-ins, macro-enabled Office files, shortcuts,
# disk images and Python bytecode. Only used to give a precise reason; the allow-list above is the rule.
BLOCKED_EXT: frozenset[str] = frozenset("""
    .exe .com .scr .pif .bat .cmd .ps1 .psm1 .psd1 .ps1xml .ps2 .psc1 .psc2 .vbs .vbe .vbscript .js .jse .wsf .wsh .wsc
    .msi .msp .mst .msu .msix .msixbundle .appx .appxbundle .appinstaller .application .xbap .gadget .lnk .url .reg
    .hta .cpl .jar .jnlp .dll .sys .drv .ocx .inf .sct .scf .msc .rdp .theme .themepack .job .website .shb .shs
    .settingcontent-ms .library-ms .search-ms .appref-ms .chm .diagcab .cab .iso .img .vhd .vhdx .dmg .pkg .apk
    .deb .rpm .sh .bash .py .pyw .pyz .pyzw .pyc .pyo .pyd
    .xll .wll .xla .xlam .ppa .ppam .docm .dotm .xlsm .xltm .xlsb .pptm .potm .ppsm .sldm .one .onepkg
    .ade .adp .mde .accde
""".split())


# ------------------------------------------------------------------ helpers

def ext_of(name: Union[str, Path]) -> str:
    """The extension the way Windows sees it: trailing dots and spaces are ignored, lower case ('' if none)."""
    base = PureWindowsPath(str(name)).name.rstrip(" .")
    return PureWindowsPath(base).suffix.lower()


def _has_stream(path: Union[str, Path]) -> bool:
    """True for an NTFS alternate data stream (``file.txt:evil.exe``, ``file::$DATA``). Only the drive's own colon is fine."""
    s = str(path)
    drive = PureWindowsPath(s).drive
    return ":" in s[len(drive):]


def _kind(ext: str) -> str:
    return "macro, program, script or installer file" if ext in BLOCKED_EXT else "type I don't recognise as safe"


def can_open(path: Union[str, Path]) -> tuple[bool, str]:
    """May ``open_file`` start this path in its default app? ``(True, '')`` or ``(False, reason)``.

    Folders are fine. Files must have an extension on OPENABLE_EXT; alternate data streams are refused.
    """
    if not str(path).strip():
        return False, "No path was given."
    p = Path(path)
    if _has_stream(p):
        return False, "Alternate data streams aren't allowed."
    try:
        if p.is_dir():
            return True, ""
    except OSError:
        pass
    ext = ext_of(p)
    if ext in OPENABLE_EXT:
        return True, ""
    if not ext:
        return False, ("I only open documents, images, audio, video and archives, and this file has no type. "
                       "Opening something unknown could run it. Open it yourself if you trust it.")
    return False, (f"I won't open {ext} files: that's a {_kind(ext)}, and opening it could run code. "
                   "I only open documents, images, audio, video and archives. Open it yourself if you trust it.")


def can_download(name: Union[str, Path]) -> tuple[bool, str]:
    """May a file with this FINAL name (after the server's file name is cleaned) be saved? ``(True, '')`` or
    ``(False, reason)``. Documents, images, archives and media only."""
    if _has_stream(name):
        return False, "Alternate data streams aren't allowed."
    ext = ext_of(name)
    if ext in DOWNLOAD_EXT:
        return True, ""
    shown = ext or "no file type"
    return False, (f"I only download documents, images, archives, audio and video, not {shown} "
                   f"({_kind(ext) if ext else 'unknown type'}).")


def url_blocked(url_path: str) -> str:
    """The blocked extension (e.g. '.pyc') when the last part of a URL path names one, else ''. A URL with no file
    name or an unknown/page extension (.php, .aspx) says nothing: the server's real file name decides later."""
    last = unquote(str(url_path or "")).replace("\\", "/").rsplit("/", 1)[-1].split(";")[0]
    ext = ext_of(last)
    return ext if ext in BLOCKED_EXT else ""
