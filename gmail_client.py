"""Gmail over its REST API, for tools/email.py and scripts/setup_gmail.py. Not a tool module.

Two separate OAuth grants, each stored as a refresh token in Windows Credential Manager (via secrets_store):

    read  -> gmail.readonly  (secret gmail_read_token): list, search and read mail. It can never send.
    send  -> gmail.send      (secret gmail_send_token): send mail, nothing else. It can never read.

plus the OAuth client fields gmail_client_id / gmail_client_secret. This module is the only reader of those
secrets. It never returns, logs or raises a token: access tokens (about an hour each) live only in this
process's memory, and refresh tokens are read from the credential store only when a new access token is needed.

The read path can never use the send token and vice versa: every request names its grant, a read request is
always a GET, the only send-grant request is POST messages/send, and each grant's access token is minted with
only its own scope.

Mail is fetched with ``format=full`` (the MIME tree as JSON): text parts come with the message, attachments are
listed by name and size and never downloaded. ``requests``, google-auth and lxml are imported on first use, so an
idle Zynx that never touches mail pays nothing for this module.

Errors are ``GmailError`` subclasses whose message is short, user-safe and free of tokens, URLs and mail content.
"""
from __future__ import annotations

import base64
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

log = logging.getLogger("zynx.gmail")

API = "https://gmail.googleapis.com/gmail/v1/users/me"
AUTH_URI = "https://accounts.google.com/o/oauth2/auth"
TOKEN_URI = "https://oauth2.googleapis.com/token"
REVOKE_URI = "https://oauth2.googleapis.com/revoke"
READ_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"
CLIENT_ID = "gmail_client_id"
CLIENT_SECRET = "gmail_client_secret"
READ_TOKEN = "gmail_read_token"
SEND_TOKEN = "gmail_send_token"
GRANTS: dict[str, tuple[str, str]] = {"read": (READ_TOKEN, READ_SCOPE), "send": (SEND_TOKEN, SEND_SCOPE)}

SETUP = r".venv\Scripts\python scripts\setup_gmail.py"
TIMEOUT = (6.0, 25.0)              # (connect, read) seconds for every Gmail request
TOKEN_TIMEOUT = 20.0               # token refresh / revoke (google-auth's own default is 120 s)
MAX_LIST = 25                      # hard cap on messages listed per call (config email.max_list is lower)
MAX_RECIPIENTS = 5
MAX_SUBJECT = 200
MAX_BODY = 3000                    # characters: = safety.OUTBOUND_SHOW_CHARS, so the whole body is on the approval card
MAX_TEXT_BYTES = 2_000_000         # a text part is cut to this before decoding
MAX_HTML_CHARS = 1_000_000         # HTML is cut to this before parsing
MAX_DEPTH = 30                     # MIME nesting deeper than this is ignored
MAX_ATTACHMENTS_SHOWN = 20

CLIENT_ID_RE = re.compile(r"\d{5,20}-[a-z0-9]{8,64}\.apps\.googleusercontent\.com")
CLIENT_SECRET_RE = re.compile(r"[A-Za-z0-9_\-]{10,100}")
_ID_RE = re.compile(r"[A-Za-z0-9_\-]{6,64}")
_ATTACHMENT_ID_RE = re.compile(r"[A-Za-z0-9_\-]{1,2048}")
_MSGID_RE = re.compile(r"<[^<>\s\x00-\x1f\x7f]{1,250}>")
_CODE_RE = re.compile(r"[A-Za-z_]{1,60}")
_ADDR_RE = re.compile(
    r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*"
    r"@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z][A-Za-z0-9-]{0,61}[A-Za-z0-9]"
)
_HEADER_BAD = re.compile(r"[\x00-\x1f\x7f\x85\u2028\u2029]")          # CR, LF and every other control in a header
_BODY_BAD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")             # controls other than tab / newline
_INVISIBLE = re.compile("[\u00ad\u034f\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")                 # keeps \t and \n
_RATE_REASONS = frozenset({"rateLimitExceeded", "userRateLimitExceeded", "dailyLimitExceeded", "quotaExceeded",
                           "RATE_LIMIT_EXCEEDED", "RESOURCE_EXHAUSTED"})
_LATIN1_LABELS = frozenset({"iso-8859-1", "iso8859-1", "iso_8859-1", "latin-1", "latin1", "l1", "cp819",
                            "us-ascii", "ascii", "ansi_x3.4-1968", "iso-ir-100"})   # WHATWG: these mean windows-1252


# ------------------------------------------------------------------ errors

class GmailError(Exception):
    """A failure with a short, user-safe message: never a token, a URL or any mail content.

    ``detail`` may name addresses (it goes only to the local model or the user, never to a cloud model).
    ``maybe_sent`` is True when a send failed in a way that might still have delivered the email."""

    def __init__(self, message: str, *, detail: str = "", maybe_sent: bool = False):
        super().__init__(message)
        self.message = message
        self.detail = detail or message
        self.maybe_sent = maybe_sent


class NotConfigured(GmailError):
    """No OAuth client or no read grant stored, or Google no longer accepts the client."""


class SendNotEnabled(GmailError):
    """The separate send grant was never given."""


class GrantRevoked(GmailError):
    """invalid_grant: the refresh token expired (7-day Testing apps) or was revoked."""


class RateLimited(GmailError):
    """HTTP 429 or a quota / rate-limit reason."""


class NetworkError(GmailError):
    """Offline, timeout, or Gmail/Google answered with a server error."""


class NotFound(GmailError):
    """No such message."""


class InvalidRequest(GmailError):
    """Bad input (address, subject, body, id, query) or a 400 from Gmail."""


def _not_configured() -> NotConfigured:
    return NotConfigured(f"Gmail isn't set up yet. On the PC, run:  {SETUP}")


def _send_not_enabled() -> SendNotEnabled:
    return SendNotEnabled(f"Sending email isn't turned on. To turn it on, run this on the PC:  {SETUP} --enable-send")


def _revoked(grant: str) -> GrantRevoked:
    if grant == "send":
        return GrantRevoked("Permission to send email has expired or was revoked. "
                            f"To turn sending back on, run this on the PC:  {SETUP} --enable-send")
    return GrantRevoked("Gmail access has expired or was revoked. Sign in again by running this on the PC:  "
                        f"{SETUP}  (if this happens every 7 days, your Google Cloud app is still in 'Testing': "
                        "the setup script explains how to publish it).")


# ------------------------------------------------------------------ secrets (the only reader of the Gmail entries)

def _secret(name: str) -> Optional[str]:
    import secrets_store

    try:
        return secrets_store.get_secret(name)
    except secrets_store.MissingSecret:
        return None
    except Exception as e:                      # keyring backend failure: say so, never the value
        log.warning("could not read a Gmail entry from the credential store (%s)", type(e).__name__)
        raise NotConfigured("I couldn't read the Gmail sign-in from Windows Credential Manager.") from None


def _has(name: str) -> bool:
    import secrets_store

    try:
        return bool(secrets_store.has_secret(name))
    except Exception:
        return False


def status() -> dict[str, bool]:
    """Which entries exist (never their values): {"client": bool, "read": bool, "send": bool}."""
    return {"client": _has(CLIENT_ID) and _has(CLIENT_SECRET), "read": _has(READ_TOKEN), "send": _has(SEND_TOKEN)}


def send_enabled() -> bool:
    return _has(SEND_TOKEN)


# ------------------------------------------------------------------ access tokens (memory only)

_lock = threading.Lock()
_access: dict[str, tuple[str, float]] = {}          # grant -> (access token, expires at epoch s)


def forget_tokens(grant: Optional[str] = None) -> None:
    """Drop cached access tokens (all, or one grant's)."""
    with _lock:
        if grant is None:
            _access.clear()
        else:
            _access.pop(grant, None)


def _grant(grant: str) -> tuple[str, str]:
    if grant not in GRANTS:
        raise ValueError("unknown Gmail grant")
    return GRANTS[grant]


def _token_transport() -> Callable[..., Any]:
    """google-auth's requests transport with our timeout (its default is 120 s)."""
    import google.auth.transport.requests as gtr

    inner = gtr.Request()

    def call(url: str, method: str = "GET", body: Any = None, headers: Any = None, timeout: Any = None, **kw: Any) -> Any:
        del timeout                                     # ours always wins
        return inner(url, method=method, body=body, headers=headers, timeout=TOKEN_TIMEOUT, **kw)

    return call


def _scope_set(value: Any) -> set[str]:
    if isinstance(value, str):
        return set(value.split())
    if isinstance(value, (list, tuple, set, frozenset)):
        return {str(s) for s in value}
    return set()


def _refresh_failure(grant: str, e: Exception) -> GmailError:
    code = ""
    args = getattr(e, "args", ())
    if len(args) > 1 and isinstance(args[1], dict):
        code = str(args[1].get("error") or "")
    if not code and args and isinstance(args[0], str):
        m = re.match(r"([a-z_]{3,40}):", args[0])
        code = m.group(1) if m else ""
    code = code if _CODE_RE.fullmatch(code or "") else "unknown"
    log.warning("Gmail %s grant: Google refused to renew the access token (%s)", grant, code)
    if code in ("invalid_grant", "invalid_scope"):
        return _revoked(grant)
    if code in ("invalid_client", "unauthorized_client", "deleted_client", "disabled_client"):
        return NotConfigured("Google no longer accepts Zynx's OAuth client (it was deleted or changed in Google "
                             f"Cloud). Run the setup again on the PC:  {SETUP}")
    if getattr(e, "retryable", False) or code in ("internal_failure", "server_error", "temporarily_unavailable"):
        return NetworkError("Google's sign-in service is having trouble. Try again in a minute.")
    return GmailError(f"Google refused to renew Gmail access ({code}). Run the setup again on the PC:  {SETUP}")


def _refresh(grant: str) -> tuple[str, float]:
    """Mint a new access token for ONE grant, restricted to that grant's scope."""
    token_name, scope = _grant(grant)
    client_id, client_secret = _secret(CLIENT_ID), _secret(CLIENT_SECRET)
    if not client_id or not client_secret:
        raise _not_configured()
    refresh = _secret(token_name)
    if not refresh:
        raise _send_not_enabled() if grant == "send" else _not_configured()
    from google.auth import exceptions as gexc
    from google.oauth2.credentials import Credentials

    creds = Credentials(None, refresh_token=refresh, token_uri=TOKEN_URI, client_id=client_id,
                        client_secret=client_secret, scopes=[scope])
    del refresh, client_secret
    try:
        creds.refresh(_token_transport())
    except gexc.RefreshError as e:
        raise _refresh_failure(grant, e) from None
    except gexc.TransportError as e:
        log.warning("Gmail %s grant: token refresh could not reach Google (%s)", grant, type(e).__name__)
        raise NetworkError("I couldn't reach Google to sign in to Gmail (no internet?).") from None
    except Exception as e:                      # requests / urllib3 errors, malformed replies
        log.warning("Gmail %s grant: token refresh failed (%s)", grant, type(e).__name__)
        raise NetworkError("Signing in to Gmail failed (network problem?). Try again in a minute.") from None
    granted = _scope_set(getattr(creds, "granted_scopes", None))
    if granted and scope not in granted:
        log.warning("Gmail %s grant: the renewed token lacks its scope", grant)
        raise _revoked(grant)
    token = creds.token
    if not token:
        raise GmailError("Google didn't return a Gmail access token. Try again in a minute.")
    expires = time.time() + 3000.0
    if getattr(creds, "expiry", None) is not None:
        try:
            from datetime import timezone

            expires = creds.expiry.replace(tzinfo=timezone.utc).timestamp()
        except Exception:
            pass
    return token, expires


def _access_token(grant: str) -> str:
    _grant(grant)
    with _lock:
        hit = _access.get(grant)
        if hit and hit[1] > time.time() + 60:
            return hit[0]
    token, expires = _refresh(grant)
    with _lock:
        _access[grant] = (token, expires)
    return token


def check_grant(grant: str) -> None:
    """Prove a grant still works by renewing its access token (no mail is read or sent). Raises GmailError."""
    forget_tokens(grant)
    _access_token(grant)


# ------------------------------------------------------------------ HTTP (one session per operation)

def _session() -> Any:
    import requests

    return requests.Session()


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _reason(r: Any) -> str:
    """First machine-readable reason in a Google error body (whitelisted characters only)."""
    try:
        data = r.json()
    except Exception:
        return ""
    err = data.get("error") if isinstance(data, dict) else None
    if not isinstance(err, dict):
        return ""
    found: list[Any] = []
    for item in err.get("errors") or []:
        if isinstance(item, dict):
            found.append(item.get("reason"))
    for item in err.get("details") or []:
        if isinstance(item, dict):
            found.append(item.get("reason"))
    found.append(err.get("status"))
    for c in found:
        if isinstance(c, str) and _CODE_RE.fullmatch(c):
            return c
    return ""


def _retry_after(r: Any) -> str:
    try:
        secs = int(float((getattr(r, "headers", None) or {}).get("Retry-After", "")))
    except (TypeError, ValueError):
        return "a minute"
    if secs <= 0:
        return "a moment"
    return f"{secs} seconds" if secs < 120 else f"{(secs + 59) // 60} minutes"


_UNCERTAIN = " The email may or may not have been sent: check your Sent folder before trying again."


def _http_failure(r: Any, grant: str, sending: bool) -> GmailError:
    status = int(getattr(r, "status_code", 0) or 0)
    reason = _reason(r)
    log.warning("Gmail %s request failed: HTTP %s (%s)", "send" if sending else "read", status, reason or "-")
    if status == 401:
        return _revoked(grant)
    if status == 429 or reason in _RATE_REASONS:
        return RateLimited(f"Gmail says slow down (too many requests). Try again in {_retry_after(r)}.")
    if status == 403:
        if reason in ("accessNotConfigured", "SERVICE_DISABLED"):
            return NotConfigured("The Gmail API is switched off in your Google Cloud project. Open "
                                 "console.cloud.google.com > APIs & Services > Library > Gmail API > Enable, "
                                 "wait a minute, then try again.")
        if reason in ("insufficientPermissions", "ACCESS_TOKEN_SCOPE_INSUFFICIENT"):
            fix = f"{SETUP} --enable-send" if grant == "send" else SETUP
            return GrantRevoked(f"The stored Gmail permission doesn't cover this. Run this on the PC:  {fix}")
        return GmailError("Gmail refused that request (HTTP 403).")
    if status == 404:
        return NotFound("I couldn't find that email. It may have been deleted, or the id is wrong.")
    if status == 400:
        if sending:
            return InvalidRequest("Gmail rejected the message (check the recipient addresses). It was not sent.")
        return InvalidRequest("Gmail didn't accept that request (check the search words or the email id).")
    if status >= 500:
        return NetworkError(f"Gmail is having trouble right now (HTTP {status}). Try again in a minute."
                            + (_UNCERTAIN if sending else ""), maybe_sent=sending)
    return GmailError(f"Gmail answered with HTTP {status}." + (_UNCERTAIN if sending else ""), maybe_sent=sending)


class _Api:
    """One logical operation with ONE grant and one HTTP session.

    The read grant may only GET; the send grant may only POST messages/send. Nothing else is possible."""

    def __init__(self, grant: str):
        _grant(grant)
        self.grant = grant
        self.session: Any = None

    def __enter__(self) -> "_Api":
        self.session = _session()
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            self.session.close()
        except Exception:
            pass

    def get(self, path: str, params: Optional[dict] = None) -> dict:
        if self.grant != "read":
            raise PermissionError("the send grant cannot read mail")
        return self._call("GET", path, params=params)

    def send(self, payload: dict) -> dict:
        if self.grant != "send":
            raise PermissionError("the read grant cannot send mail")
        return self._call("POST", "messages/send", body=payload)

    def _call(self, method: str, path: str, *, params: Optional[dict] = None, body: Optional[dict] = None) -> dict:
        import requests

        url = f"{API}/{path}"
        sending = method == "POST"
        renewed = False
        tries = 0
        while True:
            tries += 1
            headers = {"Authorization": "Bearer " + _access_token(self.grant), "Accept": "application/json"}
            try:
                r = self.session.request(method, url, params=params, json=body, headers=headers, timeout=TIMEOUT)
            except requests.ConnectTimeout:
                err: GmailError = NetworkError("I couldn't reach Gmail (no internet?).")
            except requests.Timeout:
                err = NetworkError("Gmail didn't answer in time." + (_UNCERTAIN if sending else ""), maybe_sent=sending)
            except requests.ConnectionError:
                err = NetworkError("I couldn't reach Gmail (no internet?)." + (_UNCERTAIN if sending else ""),
                                   maybe_sent=sending)
            except requests.RequestException as e:
                log.warning("Gmail request failed (%s)", type(e).__name__)
                err = NetworkError("The connection to Gmail failed." + (_UNCERTAIN if sending else ""),
                                   maybe_sent=sending)
            else:
                if r.status_code == 401 and not renewed:
                    forget_tokens(self.grant)           # the cached access token died early: renew once
                    renewed = True
                    continue
                if 200 <= r.status_code < 300:
                    try:
                        data = r.json() if r.content else {}
                    except ValueError:
                        raise GmailError("Gmail sent back something I couldn't read.") from None
                    return data if isinstance(data, dict) else {}
                err = _http_failure(r, self.grant, sending)
            if not sending and tries < 2 and isinstance(err, NetworkError):
                _sleep(1.0)                              # one retry for reads only: a send is never repeated
                continue
            raise err


# ------------------------------------------------------------------ text helpers

def clean_header(value: Any, limit: int = 200) -> str:
    """A header value as one safe line: encoded-words decoded, controls and invisible characters removed."""
    if not isinstance(value, str):
        return ""
    v = value
    if "=?" in v:
        try:
            from email.header import decode_header, make_header

            v = str(make_header(decode_header(v)))
        except Exception:
            pass
    v = _INVISIBLE.sub("", v)
    v = re.sub(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]", " ", v)
    v = re.sub(r"\s+", " ", v).strip()
    return v if len(v) <= limit else v[:limit].rstrip() + "..."


def clean_snippet(value: Any, limit: int = 160) -> str:
    import html

    return clean_header(html.unescape(value) if isinstance(value, str) else "", limit)


def _collapse_quotes(lines: list[str]) -> list[str]:
    """Runs of 3+ quoted reply lines ('> ...') become one marker line: they eat the character budget."""
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if len(run) >= 3:
            out.append(f"> [{len(run)} quoted lines not shown]")
        else:
            out.extend(run)
        run.clear()

    for line in lines:
        if line.lstrip().startswith(">"):
            run.append(line)
            continue
        flush()
        out.append(line)
    flush()
    return out


def clean_body(text: str) -> str:
    t = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n").replace("\u2029", "\n\n")
    t = _INVISIBLE.sub("", t.replace("\xa0", " "))
    t = _CONTROL.sub("", t)
    lines = _collapse_quotes([ln.rstrip() for ln in t.split("\n")])
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def cut(text: str, limit: int) -> tuple[str, bool]:
    """Truncate to ``limit`` characters, preferring a line or word boundary near the end."""
    if len(text) <= limit:
        return text, False
    piece = text[:limit]
    for sep in ("\n", " "):
        i = piece.rfind(sep)
        if i >= int(limit * 0.9):
            piece = piece[:i]
            break
    return piece.rstrip(), True


_BLOCK_TAGS = frozenset(
    "address article aside blockquote caption center dd details dialog div dl dt fieldset figcaption figure footer "
    "form h1 h2 h3 h4 h5 h6 header hr li main nav ol p pre section summary table tbody tfoot thead tr ul".split())
_DROP_XPATH = ("//script|//style|//head|//title|//noscript|//template|//svg|//object|//iframe|//canvas"
               "|//*[@hidden]|//*[@aria-hidden='true']")
_HIDDEN_STYLE = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*hidden|mso-hide\s*:\s*all"
    r"|(?:^|;)\s*(?:max-height|height|font-size|opacity)\s*:\s*0"
    r"(?:\.0+)?(?:px|em|pt|%)?\s*(?:!\s*important)?\s*(?:;|$)", re.I)
_QUOTE_XPATH = "//blockquote[@type='cite']|//div[contains(concat(' ', normalize-space(@class), ' '), ' gmail_quote ')]"
_PARA_TAGS = frozenset("blockquote dl h1 h2 h3 h4 h5 h6 hr ol p pre table ul".split())   # a blank line around these
_SOFT, _PARA = "\x01", "\x02"                        # break markers merged after the walk (never in the cleaned text)
_BREAK_RUN = re.compile(r"[ \t\n]*[\x01\x02][\x01\x02 \t\n]*")


def _strip_tags(html_text: str) -> str:
    """Fallback HTML -> text without lxml."""
    import html

    t = re.sub(r"(?is)<(script|style|head|title|template|noscript)\b.*?</\1\s*>", " ", html_text)
    t = re.sub(r"(?is)<!--.*?-->", " ", t)
    t = re.sub(r"(?i)<br\s*/?>", "\n", t)
    t = re.sub(r"(?i)</?(?:p|div|tr|li|h[1-6]|table|ul|ol|blockquote)\b[^>]*>", "\n", t)
    t = re.sub(r"(?s)<[^>]*>", " ", t)
    t = html.unescape(t)
    return "\n".join(re.sub(r"[ \t\f\v]+", " ", ln).strip() for ln in t.split("\n"))


def html_to_text(html_text: str) -> str:
    """Readable text from an HTML email: no scripts, styles or hidden elements, paragraphs kept as lines."""
    src = (html_text or "")[:MAX_HTML_CHARS]
    if not src.strip():
        return ""
    try:
        import lxml.html
        from lxml import etree
    except ImportError:
        return _strip_tags(src)
    try:
        doc = lxml.html.document_fromstring(src)
    except Exception:
        return _strip_tags(src)
    etree.strip_elements(doc, etree.Comment, etree.ProcessingInstruction, with_tail=False)
    doomed = list(doc.xpath(_DROP_XPATH))
    doomed += [e for e in doc.xpath("//*[@style]") if _HIDDEN_STYLE.search(e.get("style") or "")]
    for el in doomed:
        if el.getparent() is not None:
            el.drop_tree()                              # keeps the element's tail text
    for el in doc.xpath(_QUOTE_XPATH):
        parent = el.getparent()
        if parent is not None:
            marker = lxml.html.Element("p")
            marker.text = "[quoted earlier message not shown]"
            marker.tail = el.tail
            parent.replace(el, marker)
    out: list[str] = []
    pre = 0

    def ws(s: str) -> str:
        s = s.replace(_SOFT, "").replace(_PARA, "")
        return s if pre else re.sub(r"[ \t\n\r\f\v]+", " ", s)

    def mark(tag: str) -> str:
        return _PARA if tag in _PARA_TAGS else _SOFT

    for action, el in etree.iterwalk(doc, events=("start", "end")):
        tag = el.tag.lower() if isinstance(el.tag, str) else ""
        if action == "start":
            if tag == "br":
                out.append("\n")
            elif tag in _BLOCK_TAGS:
                out.append(mark(tag))
            if tag == "li":
                out.append("- ")
            elif tag in ("td", "th"):
                out.append(" ")
            if tag == "pre":
                pre += 1
            if el.text:
                out.append(ws(el.text))
        else:
            if tag in _BLOCK_TAGS:
                out.append(mark(tag))
            if tag == "pre":
                pre = max(0, pre - 1)
            if el.tail:
                out.append(ws(el.tail))
    # Neighbouring block edges collapse into one line break, or one blank line next to a paragraph-like block.
    text = _BREAK_RUN.sub(lambda m: "\n\n" if _PARA in m.group(0) else "\n", "".join(out))
    return "\n".join(ln.strip(" \t") for ln in text.split("\n"))


# ------------------------------------------------------------------ MIME (Gmail format=full JSON)

def b64url_decode(data: str) -> bytes:
    s = re.sub(r"[^A-Za-z0-9_\-+/]", "", data or "")
    s += "=" * (-len(s) % 4)
    try:
        return base64.urlsafe_b64decode(s)
    except (ValueError, TypeError):
        return b""


def _headers(part: Any) -> dict[str, str]:
    """Lower-case header name -> first value."""
    out: dict[str, str] = {}
    for h in (part.get("headers") if isinstance(part, dict) else None) or []:
        if isinstance(h, dict) and isinstance(h.get("name"), str) and isinstance(h.get("value"), str):
            out.setdefault(h["name"].strip().lower(), h["value"])
    return out


def _mime(part: dict) -> str:
    mt = part.get("mimeType")
    if isinstance(mt, str) and mt:
        return mt.strip().lower()
    ct = _headers(part).get("content-type", "text/plain")
    return ct.split(";", 1)[0].strip().lower() or "text/plain"


def _is_attachment(part: dict) -> bool:
    disp = _headers(part).get("content-disposition", "").strip().lower()
    return disp.startswith("attachment") or bool(part.get("filename"))


def _children(part: dict) -> list[dict]:
    return [p for p in (part.get("parts") or []) if isinstance(p, dict)]


_PLAIN_FIRST = ("text/plain", "text/html")


def _bodies(part: dict, depth: int = 0, prefer: tuple[str, str] = _PLAIN_FIRST) -> list[dict]:
    """The leaf parts that make up the readable body, in order (text/plain preferred over HTML by default)."""
    if depth > MAX_DEPTH or not isinstance(part, dict):
        return []
    mt = _mime(part)
    kids = _children(part)
    if kids or mt.startswith("multipart/"):
        if mt == "multipart/alternative":
            options = [_bodies(k, depth + 1, prefer) for k in kids if not _is_attachment(k)]
            for want in prefer:
                for opt in options:
                    if opt and all(_mime(p) == want for p in opt):
                        return opt
            return next((opt for opt in options if opt), [])
        if mt == "multipart/related":
            for k in kids:
                got = _bodies(k, depth + 1, prefer)
                if got:
                    return got
            return []
        out: list[dict] = []
        for k in kids:
            if not _is_attachment(k):
                out.extend(_bodies(k, depth + 1, prefer))
        return out
    if _is_attachment(part):
        return []
    return [part] if mt in ("text/plain", "text/html") else []


def _leaves(part: dict, depth: int = 0) -> list[dict]:
    if depth > MAX_DEPTH or not isinstance(part, dict):
        return []
    kids = _children(part)
    if not kids:
        return [part]
    out: list[dict] = []
    for k in kids:
        out.extend(_leaves(k, depth + 1))
    return out


def _attachments(payload: dict, bodies: list[dict]) -> list[tuple[str, int]]:
    chosen = {id(p) for p in bodies}
    out: list[tuple[str, int]] = []
    for leaf in _leaves(payload):
        if id(leaf) in chosen:
            continue
        mt = _mime(leaf)
        if mt.startswith("multipart/"):
            continue
        h = _headers(leaf)
        named = bool(leaf.get("filename"))
        if not named and mt in ("text/plain", "text/html") and not _is_attachment(leaf):
            continue                                    # an unchosen alternative body, not a file
        if mt.startswith("image/") and h.get("content-id") and not h.get("content-disposition", "").lower().startswith("attachment"):
            continue                                    # a picture embedded in the HTML (logo, signature)
        name = clean_header(leaf.get("filename") or "", 120) or ("forwarded message" if mt == "message/rfc822" else f"(unnamed {mt})")
        try:
            size = max(0, int((leaf.get("body") or {}).get("size") or 0))
        except (TypeError, ValueError):
            size = 0
        out.append((name, size))
    return out


def _charset(part: dict) -> str:
    ct = _headers(part).get("content-type", "")
    if not ct:
        return "utf-8"
    from email.message import Message

    m = Message()
    try:
        m["Content-Type"] = ct
        cs = m.get_content_charset() or "utf-8"
    except Exception:
        cs = "utf-8"
    return str(cs).strip().strip('"').lower()


def decode_text(data: bytes, charset: str) -> str:
    """Bytes in a declared charset -> str. Latin-1/ASCII labels mean windows-1252; a wrong label falls back."""
    import codecs

    cs = (charset or "utf-8").strip().lower()
    if cs in _LATIN1_LABELS:
        cs = "cp1252"
        if not data.isascii():                     # old mailers label UTF-8 as Latin-1; real cp1252 is rarely valid UTF-8
            try:
                return data.decode("utf-8")
            except UnicodeDecodeError:
                pass
    try:
        cs = codecs.lookup(cs).name
    except LookupError:
        cs = "utf-8"
    for candidate in dict.fromkeys((cs, "utf-8", "cp1252")):
        try:
            return data.decode(candidate)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode(cs, errors="replace")


_QP_EVIDENCE = re.compile(rb"=\r?\n|=3D|=[C-F][0-9A-F]=[89AB][0-9A-F]")


def _still_quoted_printable(data: bytes) -> bool:
    """Gmail normally undoes the transfer encoding. Quoted-printable text is pure 7-bit ASCII, so ASCII data
    with soft line breaks or encoded UTF-8 / '=' sequences was handed over still encoded."""
    return data.isascii() and bool(_QP_EVIDENCE.search(data))


def _leaf_text(part: dict, fetch: Optional[Callable[[str], bytes]]) -> str:
    body = part.get("body") or {}
    data = body.get("data")
    raw = b""
    if isinstance(data, str) and data:
        raw = b64url_decode(data[: (MAX_TEXT_BYTES // 3 + 1) * 4])
    elif fetch is not None and isinstance(body.get("attachmentId"), str):
        try:
            size = int(body.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        if size <= MAX_TEXT_BYTES and _ATTACHMENT_ID_RE.fullmatch(body["attachmentId"]):
            raw = fetch(body["attachmentId"])             # a large text BODY stored separately, never a file
    raw = raw[:MAX_TEXT_BYTES]
    cte = _headers(part).get("content-transfer-encoding", "").strip().lower()
    if cte == "quoted-printable" and _still_quoted_printable(raw):
        import quopri

        raw = quopri.decodestring(raw)
    text = decode_text(raw, _charset(part))
    return html_to_text(text) if _mime(part) == "text/html" else text


def when(internal_ms: Any, date_header: str = "") -> str:
    """Local date/time of a message from Gmail's internalDate (ms), else the Date header."""
    from datetime import datetime

    try:
        dt = datetime.fromtimestamp(int(internal_ms) / 1000)
        return dt.strftime("%a %d %b %H:%M" if dt.year == datetime.now().year else "%d %b %Y %H:%M")
    except (TypeError, ValueError, OverflowError, OSError):
        return clean_header(date_header, 60)


@dataclass
class Summary:
    id: str
    thread_id: str
    sender: str
    subject: str
    date: str
    snippet: str


@dataclass
class Message:
    id: str
    thread_id: str
    sender: str
    to: str
    cc: str
    date: str
    subject: str
    body: str
    truncated: bool
    attachments: list = field(default_factory=list)      # [(name, size bytes)], never downloaded


def parse_message(data: dict, body_chars: int = 6000, fetch: Optional[Callable[[str], bytes]] = None) -> Message:
    """A Gmail ``format=full`` message -> cleaned plain text (capped at ``body_chars``) and attachment names."""
    payload = data.get("payload") if isinstance(data.get("payload"), dict) else {}
    h = _headers(payload)
    texts: list[str] = []
    bodies: list[dict] = []
    for prefer in (_PLAIN_FIRST, _PLAIN_FIRST[::-1]):   # an empty text/plain alternative falls back to the HTML one
        bodies = _bodies(payload, prefer=prefer)
        texts = [t for t in (_leaf_text(p, fetch).strip() for p in bodies) if t]
        if texts:
            break
    body, truncated = cut(clean_body("\n\n".join(texts)), max(200, int(body_chars)))
    return Message(
        id=str(data.get("id") or ""), thread_id=str(data.get("threadId") or ""),
        sender=clean_header(h.get("from"), 200), to=clean_header(h.get("to"), 300), cc=clean_header(h.get("cc"), 300),
        date=when(data.get("internalDate"), h.get("date", "")), subject=clean_header(h.get("subject"), 300),
        body=body, truncated=truncated, attachments=_attachments(payload, bodies),
    )


def summary_from(data: dict) -> Summary:
    h = _headers(data.get("payload") if isinstance(data.get("payload"), dict) else {})
    return Summary(id=str(data.get("id") or ""), thread_id=str(data.get("threadId") or ""),
                   sender=clean_header(h.get("from"), 120), subject=clean_header(h.get("subject"), 200),
                   date=when(data.get("internalDate"), h.get("date", "")), snippet=clean_snippet(data.get("snippet")))


# ------------------------------------------------------------------ reading

_META_FIELDS = "id,threadId,labelIds,snippet,internalDate,payload/headers"


def check_id(value: Any) -> str:
    s = value.strip() if isinstance(value, str) else ""
    if not _ID_RE.fullmatch(s):
        raise InvalidRequest("That isn't a valid email id. List or search the emails first.")
    return s


def clean_query(value: Any) -> str:
    q = value if isinstance(value, str) else ""
    q = re.sub(r"\s+", " ", _INVISIBLE.sub("", re.sub(r"[\x00-\x1f\x7f]", " ", q))).strip()
    return q[:300]


def _clamp(n: Any, hi: int) -> int:
    try:
        v = int(n)
    except (TypeError, ValueError):
        v = 10
    return max(1, min(v, hi, MAX_LIST))


def _summaries(api: _Api, listing: dict, n: int) -> list[Summary]:
    out: list[Summary] = []
    for m in (listing.get("messages") or [])[:n]:
        mid = m.get("id") if isinstance(m, dict) else None
        if not isinstance(mid, str) or not _ID_RE.fullmatch(mid):
            continue
        try:
            d = api.get(f"messages/{mid}", params={"format": "metadata", "metadataHeaders": ["From", "Subject", "Date"],
                                                   "fields": _META_FIELDS})
        except NotFound:
            continue                                    # deleted between the listing and now
        out.append(summary_from(d))
    return out


def _int(v: Any) -> int:
    try:
        return max(0, int(v))
    except (TypeError, ValueError):
        return 0


def unread_count() -> int:
    """Unread messages in the inbox (exact, from the INBOX label)."""
    with _Api("read") as api:
        return _int(api.get("labels/INBOX").get("messagesUnread"))


def list_unread(n: int = 10) -> tuple[int, list[Summary]]:
    """(unread count in the inbox, newest ``n`` unread inbox messages)."""
    n = _clamp(n, MAX_LIST)
    with _Api("read") as api:
        total = _int(api.get("labels/INBOX").get("messagesUnread"))
        if total == 0:
            return 0, []
        listing = api.get("messages", params={"labelIds": ["INBOX", "UNREAD"], "maxResults": n,
                                              "fields": "messages(id,threadId),resultSizeEstimate"})
        items = _summaries(api, listing, n)
    return max(total, len(items)), items


def search(query: str, n: int = 10) -> tuple[int, list[Summary]]:
    """(Gmail's estimate of the matches, the first ``n``). ``query`` uses Gmail search syntax."""
    q = clean_query(query)
    if not q:
        raise InvalidRequest("What should I search for in your email?")
    n = _clamp(n, MAX_LIST)
    with _Api("read") as api:
        listing = api.get("messages", params={"q": q, "maxResults": n,
                                              "fields": "messages(id,threadId),resultSizeEstimate"})
        items = _summaries(api, listing, n)
    return max(_int(listing.get("resultSizeEstimate")), len(items)), items


def get_message(msg_id: str, body_chars: int = 6000) -> Message:
    mid = check_id(msg_id)
    with _Api("read") as api:
        data = api.get(f"messages/{mid}", params={"format": "full"})

        def fetch(att_id: str) -> bytes:
            got = api.get(f"messages/{mid}/attachments/{att_id}")
            return b64url_decode(got.get("data") or "")

        return parse_message(data, body_chars, fetch)


# ------------------------------------------------------------------ sending

def _split_addresses(text: str) -> list[str]:
    """Split on commas / semicolons outside quotes and angle brackets."""
    parts, buf, quoted, angle = [], [], False, 0
    for ch in text:
        if ch == '"' and not angle:
            quoted = not quoted
        elif ch == "<" and not quoted:
            angle += 1
        elif ch == ">" and not quoted and angle:
            angle -= 1
        if ch in ",;" and not quoted and not angle:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def valid_address(addr: str) -> bool:
    if not isinstance(addr, str) or len(addr) > 254 or not addr.isascii():
        return False
    if not _ADDR_RE.fullmatch(addr):
        return False
    local = addr.rsplit("@", 1)[0]
    return len(local) <= 64


def parse_recipients(to: Any) -> list[tuple[str, str]]:
    """[(display name, address)] for 1-5 valid, distinct addresses, or InvalidRequest."""
    if not isinstance(to, str) or not to.strip():
        raise InvalidRequest("Who should the email go to?")
    if _HEADER_BAD.search(to):
        raise InvalidRequest("The recipient list contains a line break or a control character, so I won't use it.")
    if len(to) > 1000:
        raise InvalidRequest("The recipient list is too long.")
    from email.utils import getaddresses

    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for chunk in _split_addresses(to):
        pairs = getaddresses([chunk])
        name, addr = pairs[0] if len(pairs) == 1 else ("", "")
        if not valid_address(addr):
            raise InvalidRequest("One of the recipients is not a valid email address. Nothing was sent.",
                                 detail=f"\"{clean_header(chunk, 80)}\" is not a valid email address "
                                        "(separate several addresses with commas). Nothing was sent.")
        key = addr.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((clean_header(name, 64).replace('"', "").replace("\\", ""), addr))
    if not out:
        raise InvalidRequest("Who should the email go to?")
    if len(out) > MAX_RECIPIENTS:
        raise InvalidRequest(f"That's {len(out)} recipients; I send to at most {MAX_RECIPIENTS} at a time. Nothing was sent.")
    return out


def check_subject(subject: Any) -> str:
    s = subject if isinstance(subject, str) else ""
    if _HEADER_BAD.search(s):
        raise InvalidRequest("The subject contains a line break or a control character, so I won't send it.")
    s = s.strip()
    if len(s) > MAX_SUBJECT:
        raise InvalidRequest(f"The subject is too long ({MAX_SUBJECT} characters at most).")
    return s


def check_body(body: Any) -> str:
    b = (body if isinstance(body, str) else "").replace("\r\n", "\n").replace("\r", "\n")
    if not b.strip():
        raise InvalidRequest("What should the email say?")
    if _BODY_BAD.search(b):
        raise InvalidRequest("The message contains invisible control characters, so I won't send it.")
    if len(b) > MAX_BODY:
        raise InvalidRequest(f"The message is too long to send from here ({MAX_BODY} characters at most).")
    return b


def _reply_subject(original: str) -> str:
    s = clean_header(original, MAX_SUBJECT - 4)
    return s if re.match(r"(?i)re\s*:", s) else ("Re: " + s if s else "Re:")


def build_message(recipients: list[tuple[str, str]], subject: str, body: str,
                  in_reply_to: str = "", references: str = "") -> Any:
    """An RFC 5322 message (CRLF, 7-bit transfer encodings). No From header: Gmail sets the signed-in account."""
    import email.policy
    from email.headerregistry import Address
    from email.message import EmailMessage

    msg = EmailMessage(policy=email.policy.SMTP.clone(cte_type="7bit"))
    msg["To"] = [Address(display_name=name, addr_spec=addr) for name, addr in recipients]
    msg["Subject"] = subject
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = references or in_reply_to
    msg.set_content(body)
    return msg


def send(to: str, subject: str, body: str, reply_to_id: str = "") -> dict:
    """Send one plain-text email with the SEND grant. A reply reads the original's ids with the READ grant.

    Returns {"id", "thread_id", "recipients"}. Raises GmailError (InvalidRequest before anything leaves the PC)."""
    recipients = parse_recipients(to)
    subj = check_subject(subject)
    text = check_body(body)
    rid = check_id(reply_to_id) if isinstance(reply_to_id, str) and reply_to_id.strip() else ""
    _access_token("send")                               # not enabled / revoked: say so before reading anything
    thread_id, in_reply_to, references = "", "", ""
    if rid:
        with _Api("read") as api:
            orig = api.get(f"messages/{rid}", params={
                "format": "metadata", "metadataHeaders": ["Message-ID", "References", "Subject"],
                "fields": "id,threadId,payload/headers"})
        h = _headers(orig.get("payload") if isinstance(orig.get("payload"), dict) else {})
        tid = orig.get("threadId")
        thread_id = tid if isinstance(tid, str) and _ID_RE.fullmatch(tid) else ""
        ids = _MSGID_RE.findall(h.get("message-id", ""))
        if ids:
            in_reply_to = ids[0]
            refs = [r for r in _MSGID_RE.findall(h.get("references", "")) if r != in_reply_to]
            references = " ".join((refs + [in_reply_to])[-20:])
        if not subj:
            subj = _reply_subject(h.get("subject", ""))
    try:
        raw = build_message(recipients, subj, text, in_reply_to, references).as_bytes()
    except (ValueError, TypeError, IndexError) as e:
        log.warning("Gmail: could not build the message (%s)", type(e).__name__)
        raise InvalidRequest("I couldn't build that email (an address or the subject is malformed). Nothing was sent.") from None
    payload: dict[str, Any] = {"raw": base64.urlsafe_b64encode(raw).decode("ascii")}
    if thread_id:
        payload["threadId"] = thread_id
    with _Api("send") as api:
        out = api.send(payload)
    log.info("Gmail: sent one email to %d recipient(s)%s", len(recipients), " (reply)" if rid else "")
    return {"id": str(out.get("id") or ""), "thread_id": str(out.get("threadId") or thread_id),
            "recipients": len(recipients)}


# ------------------------------------------------------------------ setup helpers (scripts/setup_gmail.py)

def client_config(client_id: str, client_secret: str) -> dict:
    """An "installed app" client config with Google's own endpoints (never ones read from a downloaded file)."""
    return {"installed": {"client_id": client_id, "client_secret": client_secret, "auth_uri": AUTH_URI,
                          "token_uri": TOKEN_URI, "redirect_uris": ["http://localhost"]}}


def save_client(client_id: str, client_secret: str) -> None:
    """Store the OAuth client fields (not the JSON file) and check they read back intact."""
    import secrets_store

    if not CLIENT_ID_RE.fullmatch(client_id or "") or not CLIENT_SECRET_RE.fullmatch(client_secret or ""):
        raise InvalidRequest("That OAuth client id or secret doesn't look right.")
    secrets_store.set_secret(CLIENT_ID, client_id)
    secrets_store.set_secret(CLIENT_SECRET, client_secret)
    if _secret(CLIENT_ID) != client_id or _secret(CLIENT_SECRET) != client_secret:
        raise GmailError("Windows Credential Manager did not keep the client fields intact.")
    forget_tokens()


def _make_flow(config: dict, scopes: list[str]) -> Any:
    from google_auth_oauthlib.flow import InstalledAppFlow

    return InstalledAppFlow.from_client_config(config, scopes=scopes)


_FOREIGN_MAIL_SCOPE = re.compile(r"gmail|mail\.google\.com")


def authorize(grant: str, *, open_browser: bool = True, timeout_s: int = 300) -> None:
    """Run Google's consent page for ONE grant (browser, loopback redirect on 127.0.0.1) and store its refresh token."""
    import secrets_store

    token_name, scope = _grant(grant)
    client_id, client_secret = _secret(CLIENT_ID), _secret(CLIENT_SECRET)
    if not client_id or not client_secret:
        raise _not_configured()
    what = "read your email" if grant == "read" else "send email for you"
    flow = _make_flow(client_config(client_id, client_secret), [scope])
    del client_secret
    try:
        creds = flow.run_local_server(
            host="127.0.0.1", port=0, open_browser=open_browser, timeout_seconds=timeout_s, prompt="consent",
            authorization_prompt_message="If the browser didn't open, open this link yourself:\n{url}\n",
            success_message=f"Done: Zynx may now {what}. You can close this tab.")
    except Warning:                                       # oauthlib: the user unticked the permission box
        raise GmailError(f"You didn't allow Zynx to {what} (the permission box was unticked). "
                         "Run the script again and tick it on Google's page.") from None
    except Exception as e:
        name = type(e).__name__
        log.warning("Gmail %s consent failed (%s)", grant, name)
        if "Timeout" in name:
            raise GmailError(f"Timed out waiting for you to finish signing in ({timeout_s // 60} minutes).") from None
        if "AccessDenied" in name or "access_denied" in str(e):
            raise GmailError("Sign-in was cancelled or the permission was refused.") from None
        raise GmailError(f"Google sign-in failed ({name}).") from None
    refresh = getattr(creds, "refresh_token", None)
    if not refresh:
        raise GmailError("Google didn't hand out a lasting sign-in. Remove Zynx at "
                         "https://myaccount.google.com/permissions and run the script again.")
    granted = _scope_set(getattr(creds, "granted_scopes", None)) or _scope_set(getattr(creds, "scopes", None))
    if granted and scope not in granted:
        raise GmailError(f"You didn't allow Zynx to {what}. Run the script again and tick the box.")
    extra = sorted(s for s in granted if s != scope and _FOREIGN_MAIL_SCOPE.search(s))
    if extra:
        raise GmailError("Google returned more mail permissions than this one sign-in asked for, so nothing was "
                         "stored. Remove Zynx at https://myaccount.google.com/permissions and run the script again.")
    secrets_store.set_secret(token_name, refresh)
    if _secret(token_name) != refresh:
        raise GmailError("Windows Credential Manager did not keep the sign-in intact.")
    forget_tokens(grant)
    log.info("Gmail %s grant stored", grant)


def revoke(grant: str) -> str:
    """Revoke one grant at Google, then delete it here (always). Returns a short outcome, never the token."""
    import secrets_store

    token_name, _ = _grant(grant)
    forget_tokens(grant)
    refresh = _secret(token_name)
    if not refresh:
        return "not stored"
    outcome = "revoked at Google"
    session = None
    try:
        session = _session()
        r = session.request("POST", REVOKE_URI, data={"token": refresh},
                            headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=TOKEN_TIMEOUT)
        if r.status_code != 200:
            outcome = "already invalid at Google" if _reason_oauth(r) == "invalid_token" else \
                f"Google did not confirm the revocation (HTTP {int(r.status_code)})"
    except Exception as e:
        log.warning("Gmail %s revoke failed (%s)", grant, type(e).__name__)
        outcome = "could not reach Google to revoke it"
    finally:
        del refresh
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
    secrets_store.delete_secret(token_name)
    return outcome


def _reason_oauth(r: Any) -> str:
    try:
        code = r.json().get("error", "")
    except Exception:
        return ""
    return code if isinstance(code, str) and _CODE_RE.fullmatch(code) else ""


def forget_client() -> None:
    import secrets_store

    forget_tokens()
    for name in (CLIENT_ID, CLIENT_SECRET):
        secrets_store.delete_secret(name)
