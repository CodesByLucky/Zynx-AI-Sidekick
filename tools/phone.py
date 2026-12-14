"""Send things to the owner's phone.

Both tools are Confirm tier and outbound + data-revealing: the user approves the exact file (or the
screenshot) every time. Files come only from ``share_folders`` (or ``data/tmp``, where Zynx puts
its own zips), at most 50 MB. The channel itself is Telegram's ``sendDocument`` via
``bus.services.send_document``.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import bus
import config
from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.phone")

MAX_BYTES = 50 * 1024 * 1024        # Telegram bots: documents up to 50 MB


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def _resolve(p: str | Path) -> Optional[Path]:
    try:
        return Path(p).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def _may_share(p: Path) -> bool:
    """Inside a share folder and outside the zynx folder, or inside data/tmp (our own output)."""
    tmp = _resolve(config.TMP_DIR)
    if tmp is not None and p.is_relative_to(tmp):
        return True
    root = _resolve(config.ROOT)
    if root is not None and p.is_relative_to(root):
        return False
    return any(p.is_relative_to(Path(s)) for s in config.share_folders())


@tool("send_file_to_phone", tier=Tier.CONFIRM, group="phone", path_args=("path",), path_scope="share",
      outbound=True, data_revealing=True,
      params={"path": "Full path, or one starting with a folder name like Documents\\file.pdf"})
def send_file_to_phone(path: str) -> ToolResult:
    """Send a file (50 MB max) from a share folder to the owner's phone."""
    p = _resolve(path)
    if p is None or not _may_share(p):
        return ToolResult(False, "That file isn't in a folder I'm allowed to send from.")
    if not p.is_file():
        return ToolResult(False, "That isn't a file I can send.")
    size = p.stat().st_size
    if size > MAX_BYTES:
        return ToolResult(False, f"{p.name} is {_human(size)}; Telegram allows 50 MB at most. I can send a one-time "
                                 "download link for it instead (share_link), if you want.")
    send = bus.services.send_document
    if send is None:
        return ToolResult(False, "The phone channel isn't connected.")
    try:
        send(str(p), p.name)
    except Exception as e:
        log.warning("send_document failed: %s", type(e).__name__)
        return ToolResult(False, f"I couldn't send {p.name} ({type(e).__name__}).")
    return ToolResult(True, f"Sent {p.name} ({_human(size)}) to your phone.")


def _grab():
    from PIL import ImageGrab

    return ImageGrab.grab(all_screens=True)


@tool("screenshot_to_phone", tier=Tier.CONFIRM, group="phone", outbound=True, data_revealing=True, remote_blocked=False)
def screenshot_to_phone() -> ToolResult:
    """Take a screenshot and send it to the owner's phone (it never goes to an AI)."""
    send = bus.services.send_document
    if send is None:
        return ToolResult(False, "The phone channel isn't connected.")
    tmp = Path(config.TMP_DIR)
    tmp.mkdir(parents=True, exist_ok=True)
    out = tmp / f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png"
    try:
        _grab().save(out, "PNG")
        size = out.stat().st_size
        if size > MAX_BYTES:
            return ToolResult(False, "The screenshot is too big to send.")
        send(str(out), "Screenshot")
    except Exception as e:
        log.warning("screenshot failed: %s", type(e).__name__)
        return ToolResult(False, f"I couldn't send the screenshot ({type(e).__name__}).")
    finally:
        out.unlink(missing_ok=True)         # screenshots can hold private data: do not keep them
    return ToolResult(True, "Sent a screenshot to your phone.")
