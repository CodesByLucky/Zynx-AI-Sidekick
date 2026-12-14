"""One-time download links for files too big for Telegram (PDF p.18 and p.24, weekend L4).

``share_link`` is Confirm tier (the user approves the exact file every time), outbound and data-revealing (so
it counts toward ``rate_limits.files_to_phone_per_hour``, like send_file_to_phone), and only takes files from
the share folders (``path_scope="share"``: safety canonicalises the path before the approval card is shown).

It asks ``fileserver`` for a link that works for ``fileserver.link_minutes`` minutes and only until the file
has been downloaded once, then sends the link to the owner's phone as a plain Telegram message. The file
itself never goes through Telegram: the phone downloads it over Tailscale (``tailscale serve``, reachable
only from the owner's own tailnet devices), so the 50 MB bot limit does not apply.

The link is a capability: whoever holds it (on the tailnet, before it is used up) gets the file. So it is
never in ``cloud_view`` (a cloud model sees the file name, the size and the minutes only) and never in the
audit log. It is shown on the PC only when the phone channel is down.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import bus
import config
from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.links")

SETUP_HINT = ("Big-file links aren't set up yet. Run scripts\\setup_tailscale.py on the PC once "
              "(it sets up Tailscale), then restart Zynx.")
_PUBLIC_URL = re.compile(r"https://[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?(?::\d{1,5})?")


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def _minutes(m: float) -> str:
    n = int(m) if float(m).is_integer() else round(float(m), 1)
    return f"{n} minute{'' if n == 1 else 's'}"


def public_url() -> str:
    """``fileserver.public_url`` without a trailing slash ('' when Tailscale has not been set up)."""
    try:
        fs = config.load_config().get("fileserver") or {}
    except Exception:
        log.exception("could not read the fileserver settings")
        return ""
    return str(fs.get("public_url") or "").strip().rstrip("/") if isinstance(fs, dict) else ""


def _show_on_pc(text: str) -> None:
    """Put the link in the mascot chat box (a Bridge signal, safe from a worker thread)."""
    try:
        bus.get_bridge().chat_message.emit("assistant", text)
    except Exception:
        log.debug("could not show the link in the chat box", exc_info=True)


@tool("share_link", tier=Tier.CONFIRM, group="phone", path_args=("path",), path_scope="share",
      outbound=True, data_revealing=True,
      params={"path": "Full path, or one starting with a folder name like Downloads\\big.zip"})
def share_link(path: str) -> ToolResult:
    """Send the owner's phone a one-time download link for a big file (for files over Telegram's 50 MB limit)."""
    base = public_url()
    if not base:
        return ToolResult(False, SETUP_HINT)
    if not _PUBLIC_URL.fullmatch(base):
        return ToolResult(False, "fileserver.public_url in config.yaml isn't a plain https:// address. "
                                 "Run scripts\\setup_tailscale.py again.")
    p = Path(path)
    if not p.is_file():
        return ToolResult(False, "That isn't a file I can share.")
    import fileserver                        # lazy: nothing about the link server loads until the first link

    try:
        link = fileserver.create_link(p)
    except fileserver.LinkError as e:
        return ToolResult(False, str(e))
    url = base + link.url_path
    what = f"{link.name} ({_human(link.size)})"
    valid = _minutes(link.minutes)
    message = (f"One-time download link for {what}, valid {valid}:\n{url}\n"
               "Open it on this phone with Tailscale connected. It stops working after one complete download.")
    send = bus.services.send_text
    if send is None:
        _show_on_pc(f"The phone channel isn't connected, so here is the one-time download link for {what} "
                    f"(valid {valid}, works on your Tailscale devices):\n{url}")
        return ToolResult(True, f"Made a one-time download link for {what}, valid {valid}, but the phone channel "
                                "isn't connected, so it is shown in the chat box on the PC instead.",
                          local_view=f"One-time download link for {what}, valid {valid} (phone channel not connected):\n{url}")
    try:
        send(message)
    except Exception as e:
        log.warning("share_link: sending link %s to the phone failed: %s", link.link_id, type(e).__name__)
        _show_on_pc(f"I couldn't send the link to your phone, so here it is (valid {valid}):\n{url}")
        return ToolResult(False, f"I made a one-time download link for {what} but couldn't send it to your phone "
                                 f"({type(e).__name__}). It is shown in the chat box on the PC.",
                          local_view=f"One-time download link for {what}, valid {valid} (sending failed):\n{url}")
    log.info("share_link: link %s for %s sent to the phone", link.link_id, link.name)
    return ToolResult(True, f"Sent a one-time download link for {what}, valid {valid}.")
