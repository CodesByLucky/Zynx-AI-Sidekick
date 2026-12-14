"""Tool registry, @tool decorator, ToolResult.

Tools are plain synchronous functions. They run inside safety.execute() on a worker
thread (asyncio.to_thread), so they may block but must NEVER touch Qt widgets and
must never import safety, brain or router.

Every tool returns a ToolResult with TWO views (the privacy split):
  cloud_view  - names, sizes, counts, success/failure. The only thing a cloud model sees.
  local_view  - the real content. Only ever appended to a conversation with the LOCAL model,
                or shown to the user directly.
"""
from __future__ import annotations

import importlib
import inspect
import logging
import typing
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

log = logging.getLogger("zynx.tools")


class Tier(str, Enum):
    SAFE = "safe"
    CONFIRM = "confirm"
    BLOCKED = "blocked"


@dataclass
class ToolResult:
    ok: bool
    cloud_view: str                       # safe to send to the cloud, always a short string
    local_view: Any = None                # real content; None means "same as cloud_view"
    decision: str = "ran"                 # ran | refused | denied | expired | paused | error
    error: Optional[str] = None
    files: list = field(default_factory=list)  # paths produced, for the reply channel

    def for_backend(self, cloud: bool) -> str:
        """What the brain appends to the conversation. Cloud ALWAYS gets cloud_view."""
        if cloud or self.local_view is None:
            return self.cloud_view
        return self.local_view if isinstance(self.local_view, str) else repr(self.local_view)


@dataclass
class ToolSpec:
    name: str
    fn: Callable[..., ToolResult]
    description: str
    schema: dict                          # OpenAI "tools" entry: {"type":"function","function":{...}}
    tier: Tier
    group: str
    path_args: tuple = ()                 # args that are filesystem paths; safety canonicalises + allow-lists
    path_scope: str = "allowed"           # "allowed" -> allowed_folders, "share" -> share_folders
    data_revealing: bool = False          # remote source => Confirm (screenshot, send file, clipboard...)
    outbound: bool = False                # sends data out; tainted task => Confirm
    mutates_files: bool = False           # tainted task => Confirm; counts toward file_moves_per_task
    mutates_data: bool = False            # changes the owner's own data (reminders, to-dos, calendar, notes, contacts,
                                          # clipboard history); tainted task => Confirm (no rate counter)
    bulk_arg: Optional[str] = None        # list arg; len > rate_limits.bulk_threshold => Confirm
    remote_blocked: bool = False          # Confirm tool that is Blocked when source is remote
    taints: bool = False                  # running it sets ctx.tainted = True (reads untrusted content)
    private: bool = False                 # router: needing this tool => local/rule path only
    dry_run: bool = False                 # fn accepts dry_run=True and then changes nothing


REGISTRY: dict[str, ToolSpec] = {}

_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _json_type(annotation: Any) -> str:
    if annotation is inspect.Parameter.empty:
        return "string"
    origin = typing.get_origin(annotation)
    if origin is typing.Union:  # Optional[X]
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _json_type(args[0]) if args else "string"
    if origin in (list, tuple):
        return "array"
    return _PY_TO_JSON.get(annotation, "string")


def tool(
    name: Optional[str] = None,
    *,
    tier: Tier,
    group: str,
    description: Optional[str] = None,
    params: Optional[dict] = None,        # {"arg": "what it means"} for the schema
    path_args: tuple = (),
    path_scope: str = "allowed",
    data_revealing: bool = False,
    outbound: bool = False,
    mutates_files: bool = False,
    mutates_data: bool = False,
    bulk_arg: Optional[str] = None,
    remote_blocked: bool = False,
    taints: bool = False,
    private: bool = False,
    dry_run: bool = False,
):
    """Register a tool. The JSON schema is built from the signature's type hints."""

    def decorate(fn: Callable[..., ToolResult]):
        tool_name = name or fn.__name__
        sig = inspect.signature(fn)
        hints = typing.get_type_hints(fn)
        props: dict[str, dict] = {}
        required: list[str] = []
        for pname, p in sig.parameters.items():
            if pname == "dry_run":
                continue
            prop: dict[str, Any] = {"type": _json_type(hints.get(pname, p.annotation))}
            if params and pname in params:
                prop["description"] = params[pname]
            props[pname] = prop
            if p.default is inspect.Parameter.empty:
                required.append(pname)
        desc = description or (inspect.getdoc(fn) or tool_name).splitlines()[0]
        schema = {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": desc,
                "parameters": {"type": "object", "properties": props, "required": required},
            },
        }
        if tool_name in REGISTRY:
            raise ValueError(f"duplicate tool name {tool_name!r}")
        REGISTRY[tool_name] = ToolSpec(
            name=tool_name, fn=fn, description=desc, schema=schema, tier=tier, group=group,
            path_args=tuple(path_args), path_scope=path_scope, data_revealing=data_revealing,
            outbound=outbound, mutates_files=mutates_files, mutates_data=mutates_data, bulk_arg=bulk_arg,
            remote_blocked=remote_blocked, taints=taints, private=private, dry_run=dry_run,
        )
        return fn

    return decorate


def get(name: str) -> Optional[ToolSpec]:
    return REGISTRY.get(name)


def groups() -> list[str]:
    return sorted({s.group for s in REGISTRY.values()})


def schemas(group_names: list[str]) -> list[dict]:
    """OpenAI tool schemas for only the named groups (small models need few tools)."""
    return [s.schema for s in REGISTRY.values() if s.group in group_names]


MODULES = (
    "apps", "browser", "files", "system", "reminders", "calendar", "notes",
    "media", "weather_news", "phone",
    "clipboard", "documents", "focus", "night", "contacts",
    "webctl", "email", "links", "brief", "filesearch",
)


def load_all() -> list[str]:
    """Import every tool module. A module that fails to import is logged and skipped
    (the rest of the bot keeps working). Returns the names that failed."""
    failed = []
    for mod in MODULES:
        try:
            importlib.import_module(f"tools.{mod}")
        except ModuleNotFoundError as e:
            if e.name == f"tools.{mod}":
                continue  # module not written yet
            failed.append(mod)
            log.exception("tool module %s failed to import", mod)
        except Exception:
            failed.append(mod)
            log.exception("tool module %s failed to import", mod)
    return failed
