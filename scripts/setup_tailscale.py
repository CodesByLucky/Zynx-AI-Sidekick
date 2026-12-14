"""Set up Tailscale so Zynx can send one-time download links for big files. Run in YOUR terminal:

    .\\.venv\\Scripts\\python scripts\\setup_tailscale.py              check everything, set it up, save public_url
    .\\.venv\\Scripts\\python scripts\\setup_tailscale.py --status     show the current state, change nothing
    .\\.venv\\Scripts\\python scripts\\setup_tailscale.py --off        remove Zynx's tailnet proxy, clear public_url
    .\\.venv\\Scripts\\python scripts\\setup_tailscale.py --dry-run    print the tailscale command, change nothing
    Options: --https-port N (default 443; use e.g. 8443 if 443 already serves something else), --yes (no prompt)

What it does, in order:
  1. Checks Tailscale is installed and logged in, and reads this PC's MagicDNS name (`tailscale status --json`).
  2. Checks MagicDNS and HTTPS certificates are on and reminds you of the admin-console settings
     (disable key expiry for this PC, Run unattended).
  3. Runs `tailscale serve --bg --https=443 http://127.0.0.1:<fileserver.port>`: HTTPS on your own tailnet
     ONLY, forwarded to Zynx's link server, which listens on 127.0.0.1 and nowhere else. It NEVER runs
     `tailscale funnel` (that would publish the server on the public internet), and it stops if Funnel is
     already on for that port.
  4. Verifies with `tailscale serve status --json`, then writes fileserver.public_url into config.yaml and
     changes nothing else in that file.

Zynx itself never runs tailscale. Only this script does, and only when you run it.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from config import CONFIG_PATH  # noqa: E402

LOCAL_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MIN_VERSION = (1, 52)            # the release that introduced `tailscale serve --bg <target>`
QUICK_TIMEOUT_S = 30.0
SERVE_TIMEOUT_S = 300.0          # `serve` may wait while you enable HTTPS in the admin console
ADMIN_DNS = "https://login.tailscale.com/admin/dns"
ADMIN_MACHINES = "https://login.tailscale.com/admin/machines"

# runner(args, timeout_s, live) -> (exit code, stdout, stderr). live=True shows tailscale's own output and
# prompts in this terminal instead of capturing them. Tests pass a fake runner.
Runner = Callable[[list, float, bool], "tuple[int, str, str]"]
Out = Callable[[str], None]

_DNS_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)+")
_URL_OK = re.compile(r"https://[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?(?::\d{1,5})?")


class SetupError(Exception):
    """A user-facing failure with what to do about it."""


# ------------------------------------------------------------------ running tailscale

def find_tailscale() -> Optional[str]:
    exe = shutil.which("tailscale")
    if exe:
        return exe
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"), r"C:\Program Files"):
        if base:
            cand = Path(base) / "Tailscale" / "tailscale.exe"
            if cand.is_file():
                return str(cand)
    return None


def subprocess_runner(exe: str) -> Runner:
    def run(args: list, timeout: float, live: bool = False) -> tuple[int, str, str]:
        try:
            if live:
                r = subprocess.run([exe, *args], timeout=timeout)
                return r.returncode, "", ""
            r = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124, "", f"timed out after {timeout:.0f} s"
        except OSError as e:
            return 127, "", f"could not run tailscale ({type(e).__name__})"
        return r.returncode, r.stdout or "", r.stderr or ""

    return run


class Tailscale:
    """The only way this script talks to tailscale. Refuses any funnel command outright."""

    def __init__(self, runner: Runner) -> None:
        self._runner = runner

    def run(self, args: list, timeout: float = QUICK_TIMEOUT_S, live: bool = False) -> tuple[int, str, str]:
        if any("funnel" in str(a).lower() for a in args):
            raise SetupError("refusing to run a Funnel command: Funnel would publish the link server on the internet")
        return self._runner(list(args), timeout, live)

    def json(self, args: list) -> Any:
        code, out, err = self.run(args)
        if code != 0:
            raise SetupError(f"`tailscale {' '.join(args)}` failed (exit {code}): {_last_line(err or out)}")
        text = out.strip()
        if not text or text.lower().startswith("no serve config"):
            return {}
        try:
            return json.loads(text)
        except ValueError:
            raise SetupError(f"`tailscale {' '.join(args)}` did not print JSON: {_last_line(text)}") from None


def _last_line(text: str) -> str:
    lines = [l.strip() for l in str(text).splitlines() if l.strip()]
    return lines[-1][:300] if lines else "no output"


def cmd_line(args: list) -> str:
    return "tailscale " + " ".join(args)


def serve_on_args(https_port: int, local_port: int) -> list:
    return ["serve", "--bg", f"--https={https_port}", f"http://{LOCAL_HOST}:{local_port}"]


def serve_off_args(https_port: int) -> list:
    return ["serve", f"--https={https_port}", "off"]


def parse_version(text: str) -> Optional[tuple[int, int]]:
    m = re.search(r"(\d+)\.(\d+)", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def check_cli(ts: Tailscale) -> str:
    """The installed CLI must have the `serve --bg <target>` syntax this script uses. Returns the version."""
    code, out, err = ts.run(["version"])
    version = (out or err).strip().splitlines()[0].strip() if (out or err).strip() else ""
    _, hout, herr = ts.run(["serve", "--help"])
    has_bg = re.search(r"(?m)-{1,2}bg\b", (hout or "") + "\n" + (herr or "")) is not None
    v = parse_version(version)
    if not has_bg and (v is None or v < MIN_VERSION):
        raise SetupError(f"this Tailscale ({version or 'unknown version'}) is too old: `tailscale serve --bg` needs "
                         f"{MIN_VERSION[0]}.{MIN_VERSION[1]} or newer. Update it (winget upgrade Tailscale.Tailscale) "
                         "and run this script again.")
    return version


# ------------------------------------------------------------------ parsing status

@dataclass
class TsStatus:
    backend: str                 # "Running" when logged in and connected
    dns_name: str                # "my-pc.tailnet-name.ts.net" ('' when MagicDNS is off)
    magicdns: Optional[bool]
    https: bool                  # HTTPS certificates are enabled for this PC's name
    key_expiry: str              # '' when key expiry is disabled for this PC
    online: Optional[bool]
    version: str
    tailnet: str


def parse_status(data: dict) -> TsStatus:
    me = data.get("Self") or {}
    tail = data.get("CurrentTailnet") or {}
    dns = str(me.get("DNSName") or "").strip().rstrip(".").lower()
    certs = [str(c).strip().rstrip(".").lower() for c in (data.get("CertDomains") or [])]
    magic = tail.get("MagicDNSEnabled")
    online = me.get("Online")
    return TsStatus(
        backend=str(data.get("BackendState") or ""),
        dns_name=dns if _DNS_NAME.fullmatch(dns) else "",
        magicdns=magic if isinstance(magic, bool) else None,
        https=(dns in certs) if dns else bool(certs),
        key_expiry=str(me.get("KeyExpiry") or ""),
        online=online if isinstance(online, bool) else None,
        version=str(data.get("Version") or ""),
        tailnet=str(tail.get("Name") or ""),
    )


@dataclass
class ServeState:
    target: str                  # what https://<name>:<port>/ forwards to ('' when nothing is served there)
    other_paths: list            # other paths served on that port
    funnel: bool                 # Funnel (public internet) is on for that port
    funnel_any: list             # every host:port with Funnel on


def _funnel_keys(obj: Any) -> list:
    """Every 'host:port' with Funnel on, anywhere in the serve config (including foreground sessions)."""
    found: list = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "AllowFunnel" and isinstance(v, dict):
                found += [str(hp) for hp, on in v.items() if on]
            else:
                found += _funnel_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            found += _funnel_keys(v)
    return found


def parse_serve(data: dict, dns: str, https_port: int) -> ServeState:
    want = f"{dns}:{https_port}".lower()
    handlers: dict = {}
    for hp, cfg in (data.get("Web") or {}).items():
        if str(hp).lower() == want and isinstance(cfg, dict):
            handlers = cfg.get("Handlers") or {}
    root = handlers.get("/") or {}
    target = str(root.get("Proxy") or "")
    if not target and root:
        target = "(a folder or text, not a proxy)"
    tcp = (data.get("TCP") or {}).get(str(https_port)) or {}
    if not target and tcp.get("TCPForward"):
        target = f"(raw TCP to {tcp['TCPForward']})"
    funnel_any = _funnel_keys(data)
    funnel = any(hp.lower() == want or hp.endswith(f":{https_port}") for hp in funnel_any)
    return ServeState(target=target, other_paths=sorted(p for p in handlers if p != "/"),
                      funnel=funnel, funnel_any=funnel_any)


def same_target(target: str, local_port: int) -> bool:
    t = target.strip().rstrip("/").lower().replace("://localhost:", f"://{LOCAL_HOST}:")
    return t in (f"http://{LOCAL_HOST}:{local_port}", f"{LOCAL_HOST}:{local_port}", str(local_port))


def public_url_for(dns: str, https_port: int) -> str:
    return f"https://{dns}" if https_port == 443 else f"https://{dns}:{https_port}"


# ------------------------------------------------------------------ config.yaml

def read_config(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as e:
        raise SetupError(f"could not read {path.name} ({type(e).__name__})") from None


def local_port(cfg: dict) -> int:
    fs = cfg.get("fileserver") or {}
    try:
        port = int(fs.get("port", DEFAULT_PORT)) if isinstance(fs, dict) else DEFAULT_PORT
    except (TypeError, ValueError):
        port = DEFAULT_PORT
    if not 1 <= port <= 65535:
        raise SetupError(f"fileserver.port in config.yaml must be 1-65535 (it is {port})")
    return port


def configured_https_port(cfg: dict) -> Optional[int]:
    fs = cfg.get("fileserver") or {}
    url = str(fs.get("public_url") or "") if isinstance(fs, dict) else ""
    m = re.fullmatch(r"https://[^/:]+(?::(\d+))?/?", url.strip())
    if not m:
        return None
    return int(m.group(1)) if m.group(1) else 443


def _set_public_url(text: str, url: str) -> str:
    """config.yaml text with fileserver.public_url set to ``url``. Edits one value, keeps everything else."""
    q = f'"{url}"'
    eol = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        body = line.rstrip("\r\n")
        nl = line[len(body):]
        if re.match(r"fileserver:\s*\{", body):                     # flow style: fileserver: {port: 8765, ...}
            m = re.search(r"\bpublic_url:\s*(\"[^\"\r\n]*\"|'[^'\r\n]*'|[^,}\s#]*)", body)
            if m:
                body = body[:m.start(1)] + q + body[m.end(1):]
            else:
                close = body.find("}")
                if close < 0:
                    raise SetupError("the fileserver line in config.yaml is not a one-line {...} mapping")
                inner = body[:close].rstrip()
                body = inner + ("" if inner.endswith("{") else ", ") + f"public_url: {q}" + body[close:]
            lines[i] = body + nl
            return "".join(lines)
        if re.fullmatch(r"fileserver:\s*(#.*)?", body):               # block style
            indent = 2
            for j in range(i + 1, len(lines)):
                sub = lines[j].rstrip("\r\n")
                if not sub.strip() or sub.lstrip().startswith("#"):
                    continue
                ind = len(sub) - len(sub.lstrip(" "))
                if ind == 0:
                    break
                indent = ind
                m = re.match(r"\s+public_url:\s*(\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s#]*)", sub)
                if m:
                    lines[j] = sub[:m.start(1)] + q + sub[m.end(1):] + lines[j][len(sub):]
                    return "".join(lines)
            lines.insert(i + 1, " " * indent + f"public_url: {q}{eol}")
            return "".join(lines)
    sep = "" if not text or text.endswith(("\n", "\r")) else eol
    return text + sep + f"fileserver: {{public_url: {q}}}{eol}"


def write_public_url(path: Path, url: str) -> None:
    """Set fileserver.public_url and prove (by re-parsing) that nothing else in config.yaml changed."""
    if url and not _URL_OK.fullmatch(url):
        raise SetupError(f"refusing to write an unexpected address to config.yaml: {url[:80]!r}")
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            text = f.read()
    except OSError as e:
        raise SetupError(f"could not read {path.name} ({type(e).__name__})") from None
    before = yaml.safe_load(text) or {}
    new = _set_public_url(text, url)
    expected = copy.deepcopy(before)
    fs = expected.get("fileserver")
    if not isinstance(fs, dict):
        fs = expected["fileserver"] = {}
    fs["public_url"] = url
    try:
        after = yaml.safe_load(new) or {}
    except yaml.YAMLError:
        after = None
    if after != expected:
        raise SetupError("could not update config.yaml safely, so it was left unchanged. Set it by hand: in the "
                         f'fileserver line, public_url: "{url}"')
    if new == text:
        return
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(new)
    os.replace(tmp, path)


# ------------------------------------------------------------------ the steps

NOT_INSTALLED = """Tailscale is not installed on this PC (or not on PATH).
  1. Install it:   winget install Tailscale.Tailscale
     (or download it from https://tailscale.com/download/windows)
  2. Click the Tailscale icon in the taskbar and log in.
  3. On your phone: install "Tailscale" (App Store or Google Play) and log in with the SAME account.
  4. Run this script again."""

FUNNEL_REFUSAL = """Funnel is ON for https port {port}: that publishes whatever is served there on the PUBLIC internet.
Zynx's link server must only be reachable from your own tailnet, so nothing was changed.
If you did not mean to have Funnel on, turn it off yourself, check `tailscale funnel status`, and run this
script again:
    tailscale funnel --https={port} off"""


def _admin_checklist(st: TsStatus, unattended: Optional[bool], out: Out) -> None:
    out("\nOne-time settings (Tailscale admin console and apps):")
    out(f"  [ok] MagicDNS is on (this PC is {st.dns_name}).")
    out("  [ok] HTTPS certificates are enabled.")
    if st.key_expiry:
        out(f"  [!!] Key expiry is still ON for this PC (expires {st.key_expiry[:10]}). When it expires, links stop")
        out(f"       working until you log in again. Fix: {ADMIN_MACHINES} > this PC > '...' menu >")
        out("       'Disable key expiry'.")
    else:
        out("  [ok] Key expiry is disabled for this PC.")
    if unattended is True:
        out("  [ok] Run unattended is on (Tailscale keeps running after reboot, before you log in to Windows).")
    else:
        state = "is OFF" if unattended is False else "could not be checked"
        out(f"  [!!] Run unattended {state}. Without it, links only work while you are logged in to Windows.")
        out("       Fix: Tailscale icon in the taskbar > Preferences > 'Run unattended' (the menu names vary")
        out("       between Tailscale versions; look for 'Run unattended').")
    out("  [  ] Phone: the Tailscale app (App Store or Google Play), logged in with the same account, connected (VPN on)")
    out("       when you open a link.")


def _require_ready(st: TsStatus) -> None:
    if st.backend == "NeedsLogin" or st.backend == "NeedsMachineAuth":
        raise SetupError("Tailscale is installed but this PC is not logged in (or not yet approved). Click the "
                         "Tailscale icon in the taskbar and log in, then run this script again.")
    if st.backend != "Running":
        raise SetupError(f"Tailscale is not connected (state: {st.backend or 'unknown'}). Click the Tailscale icon "
                         "in the taskbar and connect, then run this script again.")
    if not st.dns_name:
        raise SetupError(f"this PC has no MagicDNS name. Turn MagicDNS on: {ADMIN_DNS} > MagicDNS > "
                         "'Enable MagicDNS', then run this script again.")
    if not st.https:
        raise SetupError(f"HTTPS certificates are not enabled for your tailnet. Turn them on: {ADMIN_DNS} > "
                         "HTTPS Certificates > 'Enable HTTPS', then run this script again.")


def _unattended(ts: Tailscale) -> Optional[bool]:
    """Run unattended == the 'ForceDaemon' pref. Best effort (a debug command): None when it can't be read."""
    try:
        code, out, _ = ts.run(["debug", "prefs"])
        if code != 0:
            return None
        return bool((json.loads(out) or {}).get("ForceDaemon", False))
    except (SetupError, ValueError, AttributeError):
        return None


def _status_and_serve(ts: Tailscale, https_port: int) -> tuple[TsStatus, ServeState]:
    st = parse_status(ts.json(["status", "--json"]))
    _require_ready(st)
    return st, parse_serve(ts.json(["serve", "status", "--json"]), st.dns_name, https_port)


def setup(ts: Tailscale, cfg_path: Path, https_port: int, *, dry_run: bool, yes: bool,
          ask: Callable[[str], str], out: Out) -> int:
    port = local_port(read_config(cfg_path))
    version = check_cli(ts)
    out(f"Tailscale {version or '(version unknown)'} found.")
    st, serve = _status_and_serve(ts, https_port)
    _admin_checklist(st, _unattended(ts), out)
    if serve.funnel:
        raise SetupError(FUNNEL_REFUSAL.format(port=https_port))
    url = public_url_for(st.dns_name, https_port)
    if serve.target and not same_target(serve.target, port):
        raise SetupError(f"{url}/ already forwards to {serve.target}, which is not Zynx. Nothing was changed. "
                         "Run this script with another port, e.g. --https-port 8443.")
    on = serve_on_args(https_port, port)
    if serve.target:
        out(f"\n{url}/ already forwards to http://{LOCAL_HOST}:{port} (tailnet only).")
    else:
        out(f"\nThis makes {url}/ (tailnet only, never the internet) forward to Zynx's link server on "
            f"http://{LOCAL_HOST}:{port}:\n    {cmd_line(on)}")
        if dry_run:
            out(f"(dry run: nothing was run; fileserver.public_url would become {url})")
            return 0
        if not yes and ask("Run it now? [Y/n] ").strip().lower() not in ("", "y", "yes"):
            out("Nothing was changed.")
            return 1
        code, sout, serr = ts.run(on, timeout=SERVE_TIMEOUT_S, live=True)
        if code != 0:
            raise SetupError(f"`{cmd_line(on)}` failed (exit {code}){': ' + _last_line(serr or sout) if (serr or sout) else ''}. "
                             "If it asked you to enable HTTPS or Serve in the admin console, do that and run this "
                             "script again.")
        st, serve = _status_and_serve(ts, https_port)                 # verify what tailscale really did
        if serve.funnel:
            raise SetupError(FUNNEL_REFUSAL.format(port=https_port))
        if not same_target(serve.target, port):
            raise SetupError(f"after running it, `tailscale serve status` shows {serve.target or 'nothing'} on "
                             f"{url}/, not http://{LOCAL_HOST}:{port}. config.yaml was not changed.")
        out("Verified with `tailscale serve status`: tailnet only, Funnel off.")
    if dry_run:
        out(f"(dry run: fileserver.public_url would become {url})")
        return 0
    write_public_url(cfg_path, url)
    out(f"\nSaved fileserver.public_url: {url} in config.yaml.")
    out("Restart Zynx so it picks this up. Then try: \"send me a download link for <a big file in Downloads>\".")
    out("The link server itself starts only when a link is made, and listens on 127.0.0.1 only.")
    return 0


def turn_off(ts: Optional[Tailscale], cfg_path: Path, https_port: int, *, dry_run: bool, out: Out) -> int:
    port = local_port(read_config(cfg_path))
    if ts is not None:
        st = parse_status(ts.json(["status", "--json"]))
        serve = parse_serve(ts.json(["serve", "status", "--json"]), st.dns_name, https_port) if st.dns_name else None
        if serve is not None and serve.target and same_target(serve.target, port):
            off = serve_off_args(https_port)
            out(f"Removing Zynx's tailnet proxy:\n    {cmd_line(off)}")
            if dry_run:
                out("(dry run: nothing was run, config.yaml unchanged)")
                return 0
            code, sout, serr = ts.run(off)
            if code != 0:
                raise SetupError(f"`{cmd_line(off)}` failed (exit {code}): {_last_line(serr or sout)}")
            after = parse_serve(ts.json(["serve", "status", "--json"]), st.dns_name, https_port)
            if same_target(after.target, port):
                raise SetupError("tailscale still shows the proxy after turning it off; check `tailscale serve status`")
            out("Done: nothing on your tailnet forwards to Zynx any more.")
        elif serve is not None and serve.target:
            out(f"https port {https_port} forwards to {serve.target}, which is not Zynx's, so it was left alone.")
        else:
            out(f"Nothing is served on https port {https_port} for Zynx.")
    if dry_run:
        out("(dry run: config.yaml unchanged)")
        return 0
    write_public_url(cfg_path, "")
    out("Cleared fileserver.public_url in config.yaml: Zynx will not make download links until you run setup again.")
    return 0


def show_status(ts: Optional[Tailscale], cfg_path: Path, https_port: int, out: Out) -> int:
    cfg = read_config(cfg_path)
    port = local_port(cfg)
    fs = cfg.get("fileserver") if isinstance(cfg.get("fileserver"), dict) else {}
    out(f"config.yaml: fileserver.port = {port}, public_url = {str(fs.get('public_url') or '') or '(not set)'}")
    if ts is None:
        out("Tailscale: not installed (or not on PATH).")
        return 1
    st = parse_status(ts.json(["status", "--json"]))
    out(f"Tailscale: {st.backend or 'unknown'}{', ' + st.version if st.version else ''}; this PC: {st.dns_name or '(no MagicDNS name)'}")
    out(f"  HTTPS certificates: {'on' if st.https else 'OFF'}; key expiry: "
        f"{'ON until ' + st.key_expiry[:10] if st.key_expiry else 'disabled'}; run unattended: "
        f"{ {True: 'on', False: 'OFF', None: 'unknown'}[_unattended(ts)] }")
    if not st.dns_name:
        return 1
    serve = parse_serve(ts.json(["serve", "status", "--json"]), st.dns_name, https_port)
    url = public_url_for(st.dns_name, https_port)
    if serve.target and same_target(serve.target, port):
        out(f"  {url}/ -> http://{LOCAL_HOST}:{port} (Zynx link server), tailnet only")
    elif serve.target:
        out(f"  {url}/ -> {serve.target} (not Zynx)")
    else:
        out(f"  nothing is served on {url}/")
    out(f"  Funnel (public internet): {'ON for ' + ', '.join(serve.funnel_any) if serve.funnel_any else 'off'}")
    return 0


def main(argv: Optional[list] = None, *, runner: Optional[Runner] = None, cfg_path: Path = CONFIG_PATH,
         ask: Callable[[str], str] = input, out: Out = print,
         locate: Callable[[], Optional[str]] = find_tailscale) -> int:
    ap = argparse.ArgumentParser(description="Set up Tailscale for Zynx's one-time download links.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="show the current state, change nothing")
    mode.add_argument("--off", action="store_true", help="remove Zynx's tailnet proxy and clear public_url")
    ap.add_argument("--dry-run", action="store_true", help="print what would be run, change nothing")
    ap.add_argument("--https-port", type=int, default=None, help="tailnet HTTPS port (default 443)")
    ap.add_argument("--yes", action="store_true", help="do not ask before running tailscale serve")
    args = ap.parse_args(argv)
    try:
        cfg = read_config(cfg_path)
        port = local_port(cfg)
        https_port = args.https_port or configured_https_port(cfg) or 443
        if not 1 <= https_port <= 65535:
            raise SetupError("--https-port must be 1-65535")
        if runner is None:
            exe = locate()
            if exe is not None:
                runner = subprocess_runner(exe)
        ts = Tailscale(runner) if runner is not None else None
        if args.status:
            return show_status(ts, cfg_path, https_port, out)
        if args.off:
            return turn_off(ts, cfg_path, https_port, dry_run=args.dry_run, out=out)
        if ts is None:
            out(NOT_INSTALLED)
            out(f"\nWhen Tailscale is ready, this script will run:\n    {cmd_line(serve_on_args(https_port, port))}")
            out("and then save fileserver.public_url (https://<this PC>.<your tailnet>.ts.net) in config.yaml.")
            return 1
        return setup(ts, cfg_path, https_port, dry_run=args.dry_run, yes=args.yes, ask=ask, out=out)
    except SetupError as e:
        out(f"Setup stopped: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
