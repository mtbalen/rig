#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["prompt_toolkit>=3.0.50"]
# ///
"""rig: a small coding-agent harness for local models."""

from __future__ import annotations

import argparse
import base64
import collections
import datetime
import difflib
import hashlib
import http.client
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

CONFIG_DIR = Path(os.environ.get("RIG_CONFIG") or "~/.config/rig").expanduser()
DATA_DIR = Path(os.environ.get("RIG_DATA") or "~/.local/share/rig").expanduser()

DEFAULTS: dict[str, Any] = {
    "ports": [8080, 1234, 11434],  # llama-server / mlx_lm.server, LM Studio, Ollama
    "url": None,                   # fixed server instead of probing ports
    "model": None,                 # default for -m
    "context": None,               # override the detected context length
    "max_tokens": None,            # per response; None = server default (mlx_lm gets a sane one)
    "think": "default",
    "approval": "guard",
    "show_thinking": False,
    "save": False,                 # keep conversations and typed messages on disk
    "read_timeout": 1800,          # seconds of silence tolerated while the server works
    "guard_extra": [],             # extra regexes that make guard mode ask
}
FALLBACK_CTX = 32768
THINK_LEVELS = ["default", "off", "low", "medium", "high", "xhigh"]
APPROVAL_MODES = ["guard", "ask", "yolo"]
MAX_LINES, MAX_BYTES = 2000, 50000
MAX_LOG = 1 << 30


# ---------------------------------------------------------------- text helpers

ANSI_RE = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"      # OSC
    r"|\x1b[PX^_].*?\x1b\\"                    # DCS, SOS, PM, APC
    r"|\x1b\[[0-?]*[ -/]*[@-~]"                # CSI
    r"|\x1b[ -/]*[0-~]", re.S)
CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
THINK_RE = re.compile(r"^\s*<think>.*?(?:</think>|$)", re.S)


def strip_controls(text: str) -> str:
    """Remove terminal control codes; keep what a progress bar last showed."""
    text = ANSI_RE.sub("", text).replace("\r\n", "\n")
    while "\b" in text:
        shorter = re.sub(r"[^\n\b]\x08", "", text)
        if shorter == text:
            break
        text = shorter
    if "\r" in text:
        text = "\n".join(line.rstrip("\r").rsplit("\r", 1)[-1] for line in text.split("\n"))
    return CTRL_RE.sub("", text)


def clean(value: Any) -> Any:
    """Replace lone surrogates, which are not valid UTF-8 and make servers reject the request."""
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {clean(k): clean(v) for k, v in value.items()}
    return value


def visible(text: str) -> str:
    """Assistant text without an inline <think> block (servers with no reasoning parser)."""
    return THINK_RE.sub("", text or "").strip()


def one_line(text: str, width: int = 100) -> str:
    text = " ".join(strip_controls(text).split())
    return text if len(text) <= width else text[: width - 1] + "…"


def shorten(text: str, width: int, tail: bool = False) -> str:
    """Cut to the width with its spacing kept, losing the end, or the beginning for its tail."""
    if len(text) <= width:
        return text
    return "…" + text[len(text) - width + 1:] if tail else text[: width - 1] + "…"


def kilo(n: int) -> str:
    return f"{n / 1000:.1f}K" if 1000 <= n < 100000 else f"{n // 1000}K" if n >= 1000 else str(n)


def content_text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if p.get("type") == "text")
    return content or ""


def estimate(message: dict) -> int:
    """Rough token count for something the server has not counted yet."""
    content, n = message.get("content"), 8
    if isinstance(content, list):
        n += sum(1500 if p.get("type") == "image_url" else len(p.get("text", "")) / 3.5 for p in content)
    else:
        n += len(content or "") / 3.5
    n += len(message.get("reasoning_content") or message.get("reasoning") or "") / 3.5
    for call in message.get("tool_calls") or []:
        n += 12 + len(call["function"]["arguments"]) / 3.5
    return int(n)


def styled(code: str, text: str) -> str:
    return f"\x1b[{code}m{text}\x1b[0m"


# ---------------------------------------------------------------- HTTP

class RigError(Exception):
    pass


class ServerError(RigError):
    def __init__(self, message: str, status: int = 0, overflow: bool = False):
        super().__init__(message)
        self.status, self.overflow = status, overflow


class Aborted(RigError):
    pass


class Abort:
    """Abort flag that can also shut down whatever socket is in use."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self.lock = threading.Lock()
        self.sock: socket.socket | None = None

    def is_set(self) -> bool:
        return self.event.is_set()

    def attach(self, sock: socket.socket | None) -> None:
        with self.lock:
            self.sock = sock
            if sock is not None and self.event.is_set():
                self._shutdown()

    def _shutdown(self) -> None:
        try:
            if self.sock is not None:
                self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def set(self) -> None:
        with self.lock:
            self.event.set()
            self._shutdown()


class Endpoint:
    """One server: base is scheme://host:port[/prefix], without the trailing /v1."""

    def __init__(self, url: str, key: str | None = None):
        if "://" not in url:
            url = "http://" + url
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise RigError(f"not an http(s) URL: {url}")
        self.scheme, self.host = parts.scheme, parts.hostname
        self.port = parts.port or (443 if self.scheme == "https" else 80)
        path = parts.path.rstrip("/")
        self.v1 = path if re.search(r"/v\d+$", path) else path + "/v1"
        self.prefix = self.v1.rsplit("/", 1)[0]
        self.key = key
        self.kind = "openai"

    @property
    def label(self) -> str:
        return f"{self.host}:{self.port}"

    @property
    def is_local(self) -> bool:
        return self.host in ("127.0.0.1", "localhost", "::1")

    def connect(self, timeout: float) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=timeout)

    def headers(self) -> dict[str, str]:
        head = {"Content-Type": "application/json", "User-Agent": "rig"}
        if self.key:
            head["Authorization"] = f"Bearer {self.key}"
        return head

    def fetch(self, path: str, body: dict | None = None, timeout: float = 3,
              absolute: bool = False) -> tuple[int, Any, str]:
        """Returns (status, parsed JSON or None, Server header). Raises OSError if unreachable."""
        conn = self.connect(timeout)
        try:
            data = None if body is None else json.dumps(body).encode()
            conn.request("GET" if body is None else "POST", path if absolute else self.prefix + path, data,
                         self.headers())
            resp = conn.getresponse()
            raw = resp.read()
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = None
            return resp.status, parsed, resp.getheader("Server") or ""
        except http.client.HTTPException as exc:
            raise OSError(str(exc) or type(exc).__name__) from exc
        finally:
            conn.close()

    def get(self, path: str, timeout: float = 3) -> Any:
        """Parsed JSON for a 200 answer, otherwise None."""
        try:
            status, data, _ = self.fetch(path, timeout=timeout)
        except OSError:
            return None
        return data if status == 200 else None

    def stream(self, body: dict, abort: Abort, timeout: float):
        """POST a chat completion and yield each SSE JSON object."""
        conn = self.connect(10)
        try:
            try:
                conn.connect()
                conn.sock.settimeout(timeout)
                abort.attach(conn.sock)
                if abort.is_set():
                    raise Aborted()
                conn.request("POST", self.v1 + "/chat/completions",
                             json.dumps(body, ensure_ascii=False).encode("utf-8", "replace"), self.headers())
                resp = conn.getresponse()
                if resp.status != 200:
                    raise self.http_error(resp.status, resp.read())
                if "text/event-stream" not in (resp.getheader("Content-Type") or "text/event-stream"):
                    raise ServerError(f"server did not stream: {resp.read(300)!r}")
                while line := resp.readline():
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        yield None
                        return
                    try:
                        event = json.loads(data)
                    except ValueError as exc:
                        raise ServerError(f"bad stream data from server: {data[:200]!r}") from exc
                    if isinstance(event, dict) and event.get("error"):
                        raise self.http_error(0, data)
                    yield event
            except (OSError, http.client.HTTPException) as exc:
                if abort.is_set():
                    raise Aborted() from exc
                raise ServerError(f"lost the server at {self.label}: {exc or type(exc).__name__}") from exc
            if abort.is_set():
                raise Aborted()
        finally:
            abort.attach(None)
            conn.close()

    @staticmethod
    def http_error(status: int, raw: bytes) -> ServerError:
        text = raw.decode("utf-8", "replace")
        kind = ""
        try:
            err = json.loads(text)
            err = err.get("error", err) if isinstance(err, dict) else err
            if isinstance(err, dict):
                kind, text = str(err.get("type", "")), str(err.get("message") or err)
            else:
                text = str(err)
        except ValueError:
            pass
        overflow = "exceed_context" in kind or bool(
            re.search(r"context (size|length|window)|too many tokens|exceeds.*context", text, re.I))
        prefix = f"server error {status}: " if status else "server error: "
        return ServerError(prefix + one_line(text, 500), status, overflow)


# ---------------------------------------------------------------- discovery

EMBED_RE = re.compile(r"embed|rerank|(^|[/_-])(bge|e5|gte|minilm|ms-marco)([-_.]|$)|whisper|kokoro", re.I)


@dataclass
class Model:
    id: str
    server: Endpoint
    name: str = ""
    ctx: int = FALLBACK_CTX
    ctx_known: bool = False
    vision: bool = False
    loaded: bool = True
    note: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            self.name = re.sub(r"\.gguf$", "", self.id.rstrip("/").rsplit("/", 1)[-1])

    def set_ctx(self, value: Any) -> None:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            self.ctx, self.ctx_known = value, True


def list_models(server: Endpoint, timeout: float = 3) -> list[Model]:
    """Chat models on one server, with loaded context and vision where it reports them."""
    status, data, banner = server.fetch(server.v1 + "/models", timeout=timeout, absolute=True)
    if status in (401, 403):
        raise RigError(f"{server.label} wants an API key (set RIG_API_KEY)")
    rows = data.get("data") if isinstance(data, dict) else None
    if status != 200 or not isinstance(rows, list):
        raise RigError(f"{server.label} has no usable /v1/models (HTTP {status})")
    rows = [r for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)]
    if any(r.get("owned_by") == "llamacpp" for r in rows):
        server.kind = "llama.cpp"
        models = llamacpp_models(server, rows)
    elif any(r.get("owned_by") == "basalt" for r in rows):
        server.kind = "basalt"
        models = llamacpp_models(server, rows)  # same listing and /props as llama-server
    elif any(r.get("owned_by") == "tabbyAPI" for r in rows):
        server.kind = "tabbyapi"
        models = tabbyapi_models(server, rows)
    elif isinstance(tags := server.get("/api/tags"), dict) and isinstance(tags.get("models"), list):
        server.kind = "ollama"
        models = ollama_models(server, tags["models"])
    elif isinstance(lms := server.get("/api/v1/models"), dict) and isinstance(lms.get("models"), list):
        server.kind = "lmstudio"
        models = lmstudio_models(server, lms["models"])
    elif banner.startswith("BaseHTTP") and isinstance(server.fetch("/health")[1], dict):
        # Any status will do: /health answers 503 once the model has failed to load.
        server.kind = "mlx"
        models = mlx_models(server, rows)
    else:
        models = []
        for row in rows:
            model = Model(row["id"], server)
            model.set_ctx(row.get("max_model_len"))  # vLLM
            models.append(model)
    return [m for m in models if not EMBED_RE.search(m.id)]


def llamacpp_models(server: Endpoint, rows: list[dict]) -> list[Model]:
    models = []
    for row in rows:
        model = Model(row["id"], server)
        state = (row.get("status") or {}).get("value") if isinstance(row.get("status"), dict) else None
        model.loaded = state in (None, "loaded")
        model.vision = "image" in ((row.get("architecture") or {}).get("input_modalities") or [])
        model.set_ctx((row.get("meta") or {}).get("n_ctx"))
        models.append(model)
    if len(models) == 1:
        llamacpp_props(models[0], "/props")
    return models


def llamacpp_props(model: Model, path: str) -> None:
    """/props describes the running slot, so it wins over the listing."""
    props = model.server.get(path)
    if isinstance(props, dict):
        model.set_ctx((props.get("default_generation_settings") or {}).get("n_ctx"))
        if isinstance(props.get("modalities"), dict):
            model.vision = bool(props["modalities"].get("vision"))


def tabbyapi_models(server: Endpoint, rows: list[dict]) -> list[Model]:
    """The listing has no usable context length; /v1/model describes the one loaded model. Its id can
    be a folder name that differs from the listed one, which only matters if several are listed."""
    models = [Model(row["id"], server) for row in rows]
    card = server.get("/v1/model")
    if not isinstance(card, dict):
        return models
    params = card.get("parameters") or {}
    match = models if len(models) == 1 else [m for m in models if m.id == card.get("id")]
    for model in models:
        model.loaded = not match or model in match
    for model in match:
        model.set_ctx(params.get("max_seq_len"))
        if model.ctx_known and isinstance(cache := params.get("cache_size"), int) and cache > 0:
            model.set_ctx(min(model.ctx, cache))  # a prompt cannot outgrow the cache
        model.vision = bool(params.get("use_vision"))
    return models


def ollama_models(server: Endpoint, tags: list[dict]) -> list[Model]:
    running = {m.get("model"): m for m in (server.get("/api/ps") or {}).get("models") or []}
    models = []
    for tag in tags:
        mid = tag.get("model") or tag.get("name")
        if not mid:
            continue
        model = Model(mid, server, name=mid, loaded=mid in running)
        try:
            _, info, _ = server.fetch("/api/show", {"model": mid})
        except OSError:
            info = None
        caps = (info or {}).get("capabilities") or []
        if caps and "completion" not in caps:
            continue
        model.vision = "vision" in caps
        if model.loaded:
            model.set_ctx(running[mid].get("context_length"))
        models.append(model)
    return models


def lmstudio_models(server: Endpoint, rows: list[dict]) -> list[Model]:
    models = []
    for row in rows:
        if row.get("type") != "llm":
            continue
        vision = bool((row.get("capabilities") or {}).get("vision"))
        for inst in row.get("loaded_instances") or []:
            model = Model(inst["id"], server, name=inst["id"], vision=vision)
            model.set_ctx((inst.get("config") or {}).get("context_length"))
            models.append(model)
        if not row.get("loaded_instances"):
            models.append(Model(row["key"], server, name=row["key"], vision=vision, loaded=False))
    return models


def mlx_models(server: Endpoint, rows: list[dict]) -> list[Model]:
    """mlx_lm.server lists everything in the Hugging Face cache, not what it has loaded, and never
    reports a context length. "default_model" means the one given with --model."""
    started = mlx_started_model(server.port) if server.is_local else None
    models = []
    if started or not server.is_local:
        name = Path(started).name if started else "default_model"
        first = Model("default_model", server, name=name)
        if started:
            first.set_ctx(mlx_config_context(started))
        models.append(first)
    for row in rows:
        if row["id"] == started or (started and row["id"] == os.path.realpath(started)):
            continue
        model = Model(row["id"], server, loaded=False)
        if server.is_local:
            model.set_ctx(mlx_config_context(row["id"]))
        models.append(model)
    return models


def mlx_started_model(port: int) -> str | None:
    try:
        out = subprocess.run(["ps", "axo", "args="], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        if re.search(r"mlx_lm[./ ]server", line):
            found = re.search(r"--port[= ](\d+)", line)
            model = re.search(r"--model[= ](.+?)(?= --|$)", line)
            if int(found.group(1) if found else 8080) == port and model:
                return model.group(1).strip()
    return None


def mlx_config_context(model: str) -> int | None:
    """MLX allocates its cache as it goes, so the model's own limit is the real limit."""
    root = Path(model).expanduser()
    if not root.is_dir():
        hub = Path(os.environ.get("HF_HUB_CACHE") or
                   Path(os.environ.get("HF_HOME") or "~/.cache/huggingface").expanduser() / "hub")
        snaps = sorted((hub / ("models--" + model.replace("/", "--")) / "snapshots").glob("*/config.json"))
        if not snaps:
            return None
        root = snaps[-1].parent
    try:
        conf = json.loads((root / "config.json").read_text())
    except (OSError, ValueError):
        return None
    return (conf.get("text_config") or conf).get("max_position_embeddings")


def discover(cfg: dict, url: str | None) -> tuple[list[Model], list[str]]:
    """All chat models on the chosen server or on the configured local ports, plus problems seen."""
    url = url or cfg["url"]
    if url:
        try:
            return list_models(Endpoint(url, os.environ.get("RIG_API_KEY")), 10), []
        except OSError as exc:
            raise RigError(f"cannot reach {url}: {exc}") from exc
    found: dict[int, list[Model]] = {}
    problems: dict[int, str] = {}

    def probe(port: int) -> None:
        try:
            found[port] = list_models(Endpoint(f"http://127.0.0.1:{port}/v1"))
        except OSError:
            pass
        except Exception as exc:
            problems[port] = str(exc)

    threads = [threading.Thread(target=probe, args=(p,), daemon=True) for p in cfg["ports"]]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    return [m for p in cfg["ports"] for m in found.get(p, [])], list(problems.values())


def pick_model(models: list[Model], fragment: str | None) -> Model:
    if fragment:
        want = fragment.lower()
        exact = [m for m in models if want in (m.id.lower(), m.name.lower())]
        hits = exact or [m for m in models if want in m.name.lower() or want in m.id.lower()]
        if not hits:
            raise RigError(f"no model matches {fragment!r}; available: {', '.join(m.name for m in models) or 'none'}")
        models = hits
    if not models:
        raise RigError("no chat model found")
    return next((m for m in models if m.loaded), models[0])


def activate(model: Model, cfg: dict) -> None:
    """Make sure the context length belongs to the model as it is actually running."""
    server = model.server
    if server.kind == "ollama" and not (model.loaded and model.ctx_known):
        status, data, _ = server.fetch("/api/generate", {"model": model.id}, timeout=300)
        if status != 200:
            raise RigError(f"Ollama could not load {model.id}: {data}")
        for row in (server.get("/api/ps") or {}).get("models") or []:
            if row.get("model") == model.id:
                model.set_ctx(row.get("context_length"))
                model.loaded = True
    elif server.kind == "llama.cpp" and not model.ctx_known:
        llamacpp_props(model, "/props?model=" + urllib.parse.quote(model.id, safe=""))
    if cfg["context"]:
        model.set_ctx(cfg["context"])
    if not model.ctx_known:
        model.note = f"server does not report its context length; assuming {model.ctx}"
    elif model.ctx < 16384:
        model.note = f"only {model.ctx} tokens of context are loaded, which is tight for coding"
        if server.kind == "ollama":
            model.note += " (set OLLAMA_CONTEXT_LENGTH before starting Ollama)"


def refresh_context(model: Model, cfg: dict) -> bool:
    """Some servers only load on the first request; ask again afterwards. True if it changed."""
    if model.ctx_known or cfg["context"] or model.server.kind not in (
            "lmstudio", "llama.cpp", "basalt", "ollama", "tabbyapi"):
        return False
    try:
        now = [m for m in list_models(model.server) if m.id == model.id and m.ctx_known]
    except (OSError, RigError):
        return False
    if now:
        model.ctx, model.vision, model.ctx_known, model.loaded = now[0].ctx, now[0].vision, True, True
    return bool(now)


# ---------------------------------------------------------------- tools

@dataclass
class Result:
    text: str
    error: bool = False
    images: list[str] = field(default_factory=list)  # data URLs
    diff: str = ""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., Any]
    builtin: bool = False

    def schema(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}


@dataclass
class ToolEnv:
    cwd: str
    ctx: int
    vision: bool
    abort: Abort

    @property
    def max_bytes(self) -> int:
        return min(MAX_BYTES, max(2000, self.ctx * 3 // 8 * 3))  # 3/8 of the context at ~3 bytes a token

    def path(self, path: str) -> str:
        return os.path.normpath(os.path.join(self.cwd, os.path.expanduser(path)))


IMAGE_MAGIC = [(b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"),
               (b"GIF87a", "image/gif"), (b"GIF89a", "image/gif")]


def image_type(head: bytes) -> str | None:
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1"):
        return "image/heic"
    return next((mime for magic, mime in IMAGE_MAGIC if head.startswith(magic)), None)


def load_image(path: str) -> str:
    """Data URL. Formats servers often cannot decode, and large files, go through macOS sips."""
    with open(path, "rb") as fh:
        data = fh.read()
    mime = image_type(data[:16])
    if not mime:
        raise RigError(f"not a supported image: {path}")
    if (mime not in ("image/png", "image/jpeg") or len(data) > 3_000_000) and shutil.which("sips"):
        with tempfile.TemporaryDirectory(prefix="rig-") as tmp:
            out = os.path.join(tmp, "image.jpg")
            cmd = ["sips", "-s", "format", "jpeg"] + (["-Z", "2048"] if len(data) > 3_000_000 else [])
            done = subprocess.run(cmd + [path, "--out", out], capture_output=True, timeout=60)
            if done.returncode == 0 and os.path.exists(out):
                data, mime = Path(out).read_bytes(), "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def tool_read(env: ToolEnv, path: str, offset: int = 1, limit: int = MAX_LINES) -> Result:
    full = env.path(path)
    if os.path.isdir(full):
        return Result(f"{path} is a directory; list it with bash: ls", True)
    if not os.path.exists(full):
        return Result(f"File not found: {path}", True)
    if not os.path.isfile(full):
        return Result(f"{path} is not a regular file", True)
    with open(full, "rb") as fh:
        head = fh.read(8192)
    if mime := image_type(head):
        if not env.vision:
            return Result(f"{path} is an image ({mime}) and this model cannot see images", True)
        return Result(f"Image {path} ({mime}) is attached in the next message.", images=[load_image(full)])
    if b"\0" in head:
        return Result(f"{path} is a binary file ({os.path.getsize(full)} bytes); inspect it with bash", True)
    offset, limit = max(1, offset), max(1, min(limit, MAX_LINES))
    lines: list[bytes] = []
    size = total = 0
    stopped = cut = False
    with open(full, "rb") as fh:
        for raw in fh:
            total += 1
            if total < offset or stopped or len(lines) >= limit:
                continue
            raw = raw.rstrip(b"\r\n")
            if size + len(raw) + 1 > env.max_bytes:
                stopped = True
                if not lines:
                    lines.append(raw[: env.max_bytes])
                    cut = True
                continue
            lines.append(raw)
            size += len(raw) + 1
    if total == 0:
        return Result("(empty file)")
    if offset > total:
        return Result(f"offset {offset} is past the end; {path} has {total} lines", True)
    last = offset + len(lines) - 1
    text = b"\n".join(lines).decode("utf-8", "replace")
    if cut:
        text += (f"\n[Line {offset} is too long and was cut at {env.max_bytes} bytes. For more of it use bash: "
                 f"sed -n '{offset}p' {shlex.quote(path)} | cut -c{env.max_bytes + 1}-]")
    if last < total:
        text += f"\n[Showing lines {offset}-{last} of {total}. Continue with offset={last + 1}.]"
    return Result(text)


def kill_group(proc: subprocess.Popen) -> None:
    """TERM then KILL the command's own process group."""
    def send(sig: int) -> bool:
        try:
            os.killpg(proc.pid, sig)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            # macOS refuses the whole group if one member is a zombie or changed user: go one by one.
            try:
                pids = subprocess.run(["pgrep", "-g", str(proc.pid)], capture_output=True, text=True,
                                      timeout=5).stdout.split()
            except (OSError, subprocess.SubprocessError):
                pids = [str(proc.pid)]
            hit = False
            for pid in pids:
                try:
                    os.kill(int(pid), sig)
                    hit = True
                except (ProcessLookupError, PermissionError):
                    pass
            return hit

    if send(signal.SIGTERM):
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            proc.poll()
            if not send(0):
                break
            time.sleep(0.03)
        else:
            send(signal.SIGKILL)
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        pass


def tail_file(path: str, max_bytes: int, max_lines: int = MAX_LINES) -> tuple[str, bool]:
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        fh.seek(max(0, size - max_bytes))
        raw = fh.read(max_bytes)
    cut = size > max_bytes
    if cut and b"\n" in raw[:-1]:
        raw = raw.split(b"\n", 1)[1]
    lines = strip_controls(raw.decode("utf-8", "replace")).rstrip().split("\n")
    if len(lines) > max_lines:
        lines, cut = lines[-max_lines:], True
    return "\n".join(lines), cut


def run_shell(command: str, cwd: str, timeout: float, abort: Abort, max_bytes: int) -> Result:
    fd, log = tempfile.mkstemp(prefix="rig-", suffix=".log")
    env = dict(os.environ, PAGER="cat", GIT_PAGER="cat", TERM="dumb", GIT_TERMINAL_PROMPT="0")
    why = ""
    try:
        proc = subprocess.Popen(["/bin/bash", "-c", command], cwd=cwd, stdin=subprocess.DEVNULL, stdout=fd,
                                stderr=subprocess.STDOUT, start_new_session=True, env=env)
    except (OSError, ValueError) as exc:
        os.unlink(log)
        return Result(f"could not start the command: {exc}", True)
    finally:
        os.close(fd)
    try:
        end, step = time.monotonic() + timeout, 0.005
        while proc.poll() is None:
            if abort.event.wait(step):
                why = "aborted by the user"
            elif time.monotonic() > end:
                why = f"timed out after {timeout:g}s"
            elif os.path.getsize(log) > MAX_LOG:
                why = "stopped: more than 1 GB of output"
            if why:
                break
            step = min(0.05, step * 1.5)
    finally:
        if proc.poll() is None:
            kill_group(proc)
    text, cut = tail_file(log, max_bytes)
    notes = []
    if cut:
        notes.append(f"[Output cut to its tail. Full log: {log}]")
    else:
        try:
            # A background process may still be writing; only tidy up when the log cannot grow.
            os.killpg(proc.pid, 0)
            notes.append(f"[Background process still running; its output goes to {log}]")
        except ProcessLookupError:
            os.unlink(log)
        except PermissionError:
            pass
    if why:
        notes.append(f"[Command {why}; its process group was killed]")
    elif proc.returncode:
        notes.append(f"[Exit code {proc.returncode}]")
    return Result("\n".join([text or "(no output)"] + notes), bool(why or proc.returncode))


def tool_bash(env: ToolEnv, command: str, timeout: int = 120) -> Result:
    return run_shell(command, env.cwd, max(1, min(timeout, 86400)), env.abort, env.max_bytes)


def make_diff(old: str, new: str, path: str) -> str:
    a, b = old.splitlines(), new.splitlines()
    if len(a) + len(b) > 40000:
        return f"({len(a)} -> {len(b)} lines)"
    return "\n".join(difflib.unified_diff(a, b, path, path, lineterm="", n=3))


def find_spans(text: str, old: str) -> list[tuple[int, int]]:
    """Exact matches (including overlapping ones, so 'unique' really means unique)."""
    spans, at = [], text.find(old)
    while at >= 0:
        spans.append((at, at + len(old)))
        at = text.find(old, at + 1)
    return spans


def find_line_spans(text: str, old: str) -> list[tuple[int, int]]:
    """Whole-line matches ignoring trailing whitespace."""
    want = [line.rstrip() for line in old.split("\n")]
    ends_nl = len(want) > 1 and want[-1] == "" and old.endswith("\n")
    if ends_nl:
        want.pop()
    if not any(want):
        return []
    lines = re.findall(r"[^\n]*\n|[^\n]+$", text)
    bare, starts, pos = [line.rstrip() for line in lines], [], 0
    for line in lines:
        starts.append(pos)
        pos += len(line)
    spans = []
    for i in range(len(lines) - len(want) + 1):
        if bare[i] == want[0] and bare[i:i + len(want)] == want:
            last = lines[i + len(want) - 1]
            tail = len(last) if ends_nl else len(last.rstrip("\r\n"))
            spans.append((starts[i], starts[i + len(want) - 1] + tail))
    return spans


def tool_edit(env: ToolEnv, path: str, old_text: str, new_text: str, replace_all: bool = False) -> Result:
    full = env.path(path)
    if not os.path.isfile(full):
        return Result(f"File not found: {path}. Use write to create it.", True)
    if not old_text:
        return Result("old_text is empty; use write to create or replace a whole file", True)
    if old_text == new_text:
        return Result("old_text and new_text are the same; nothing to do", True)
    try:
        text = Path(full).read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return Result(f"{path} is not UTF-8 text; edit it with bash", True)
    crlf = text.count("\r\n") * 2 > text.count("\n")
    old_lf = old_text.replace("\r\n", "\n")
    new = new_text.replace("\r\n", "\n").replace("\n", "\r\n") if crlf else new_text
    spans, how = find_spans(text, old_text), ""
    if not spans and "\r\n" in text:
        spans = find_spans(text, old_lf.replace("\n", "\r\n"))
    if not spans:
        spans, how = find_line_spans(text, old_lf), " (matched ignoring trailing whitespace)"
    if not spans:
        return Result(f"old_text was not found in {path}. Read the file again and copy the text exactly, "
                      "including indentation.", True)
    if len(spans) > 1 and not replace_all:
        where = ", ".join(str(text.count("\n", 0, s) + 1) for s, _ in spans[:10])
        return Result(f"old_text matches {len(spans)} places in {path} (lines {where}). Add surrounding lines to "
                      "make it unique, or set replace_all.", True)
    out, pos, count = [], 0, 0
    for start, end in spans:
        if start < pos:
            continue  # overlapping match already replaced
        out += [text[pos:start], new]
        pos, count = end, count + 1
    result = "".join(out) + text[pos:]
    if result == text:
        return Result("The edit would not change the file.", True)
    Path(full).write_bytes(result.encode("utf-8"))
    return Result(f"Edited {path}: {count} replacement{'s' if count != 1 else ''}{how}.",
                  diff=make_diff(text, result, path))


def tool_write(env: ToolEnv, path: str, content: str) -> Result:
    full = env.path(path)
    if os.path.isdir(full):
        return Result(f"{path} is a directory", True)
    old = ""
    if existed := os.path.exists(full):
        try:
            old = Path(full).read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            pass
    os.makedirs(os.path.dirname(full), exist_ok=True)
    Path(full).write_bytes(content.encode("utf-8", "replace"))
    n = len(content.splitlines())
    return Result(f"{'Replaced' if existed else 'Created'} {path} ({n} line{'s' if n != 1 else ''}).",
                  diff=make_diff(old, content, path))


def _obj(required: list[str], **props: tuple[str, str]) -> dict:
    return {"type": "object", "required": required, "properties": {
        k: {"type": kind, "description": text} for k, (kind, text) in props.items()}}


BUILTIN_TOOLS = [
    Tool("read", "Read a text file, or look at an image. Long files come in parts; the result says how to continue.",
         _obj(["path"], path=("string", "File path"), offset=("integer", "First line, from 1"),
              limit=("integer", "Maximum lines (default and most: 2000)")), tool_read, True),
    Tool("bash", "Run a bash command in the working directory. Each call is a fresh shell without stdin. Long output "
         "is cut to its tail and saved to a log. Start servers in the background with &.",
         _obj(["command"], command=("string", "Command to run"), timeout=("integer", "Seconds (default 120)")),
         tool_bash, True),
    Tool("edit", "Replace text in a file. old_text must match exactly and be unique unless replace_all is true.",
         _obj(["path", "old_text", "new_text"], path=("string", "File path"), old_text=("string", "Text to find"),
              new_text=("string", "Replacement"), replace_all=("boolean", "Replace every match")), tool_edit, True),
    Tool("write", "Create a file or replace it completely. Parent directories are made.",
         _obj(["path", "content"], path=("string", "File path"), content=("string", "Whole file content")),
         tool_write, True),
]


def _no_const(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


def parse_arguments(raw: Any) -> tuple[dict, str]:
    """(arguments, error). Always returns something that serialises to valid JSON."""
    if isinstance(raw, dict):
        return clean(raw), ""
    raw = raw or ""
    if not raw.strip():
        return {}, ""
    try:
        value = json.loads(raw, strict=False, parse_constant=_no_const)
        if isinstance(value, str):  # some models encode twice
            value = json.loads(value, strict=False, parse_constant=_no_const)
        if not isinstance(value, dict):
            raise ValueError("arguments must be a JSON object")
        return clean(value), ""
    except (ValueError, RecursionError) as exc:
        return {"malformed_arguments": clean(raw[:1000])}, f"The arguments were not valid JSON: {exc}"


def check_arguments(schema: dict, args: dict) -> tuple[dict, str]:
    """Check names and simple types, converting harmless mismatches such as "5" for 5."""
    props = schema.get("properties") or {}
    missing = [k for k in schema.get("required") or [] if k not in args or args[k] is None]
    unknown = [k for k in args if k not in props] if schema.get("additionalProperties") is not True else []
    problems = []
    if missing:
        problems.append("missing " + ", ".join(missing))
    if unknown:
        problems.append("unknown " + ", ".join(unknown))
    out = {}
    for key, value in args.items():
        if key in unknown or value is None:
            continue
        kind = (props.get(key) or {}).get("type")
        if kind == "integer" and not (isinstance(value, int) and not isinstance(value, bool)):
            try:
                number = float(value) if not isinstance(value, bool) else None
                value = int(number) if number is not None and number == int(number) else None
            except (TypeError, ValueError, OverflowError):
                value = None
        elif kind == "boolean" and not isinstance(value, bool):
            value = {"true": True, "false": False}.get(str(value).lower())
        elif kind == "string" and not isinstance(value, str):
            value = None
        if value is None:
            problems.append(f"{key} must be of type {kind}")
        else:
            out[key] = value
    if problems:
        return {}, f"Bad arguments: {'; '.join(problems)}. Expected: {', '.join(props) or 'none'}."
    return out, ""


# ---------------------------------------------------------------- approval guard
# Pattern matching on the command text. It catches accidents, it is not a sandbox.

SHELLS = {"sh", "bash", "zsh", "dash", "ksh", "fish"}
KEYWORDS = {"if", "then", "else", "elif", "do", "while", "until", "!", "{", "}", "time", "fi", "done", "coproc"}
# wrapper -> options that take a value
WRAPPERS = {"env": "uSCP", "nohup": "", "command": "", "exec": "a", "builtin": "", "nice": "n", "stdbuf": "ioe",
            "caffeinate": "tw", "timeout": "sk", "gtimeout": "sk", "xargs": "InPLsEJRSd", "arch": "", "parallel": "jN"}
HEREDOC_RE = re.compile(r"(?<!<)<<-?[ \t]*(['\"]?)([A-Za-z_][\w.-]*)\1([^\n]*)\n((?:.*?\n)??)[ \t]*\2(?=\n|$)", re.S)


@dataclass
class Simple:
    words: list[str] = field(default_factory=list)
    nested: list[str] = field(default_factory=list)  # scripts inside $(...), `...`, <(...)
    redirects: list[str] = field(default_factory=list)
    piped: bool = False                               # reads from the previous command


def _matching(text: str, i: int) -> int:
    """Index of the ')' closing the '(' just before i, minding quotes."""
    depth, quote = 1, ""
    while i < len(text):
        c = text[i]
        if c == "\\" and quote != "'":
            i += 1
        elif quote:
            quote = "" if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if not depth:
                return i
        i += 1
    return len(text)


def split_shell(text: str) -> list[Simple]:
    """Split a script into simple commands. Forgiving: it never raises."""
    out, word, redirect = [Simple()], None, False
    text = text.replace("\\\n", " ")
    i, quote = 0, ""

    def end_word() -> None:
        nonlocal word, redirect
        if word is not None:
            (out[-1].redirects if redirect else out[-1].words).append(word)
            redirect = False
        word = None

    while i < len(text):
        c, two = text[i], text[i:i + 2]
        if quote == "'":
            if c == "'":
                quote = ""
            else:
                word = (word or "") + c
        elif c == "\\":
            word = (word or "") + text[i + 1:i + 2]
            i += 1
        elif two == "$(" and text[i:i + 3] != "$((" or (two in ("<(", ">(") and not quote):
            end = _matching(text, i + 2)
            out[-1].nested.append(text[i + 2:end])
            word = (word or "") + "$()"
            i = end
        elif c == "`":
            end = text.find("`", i + 1)
            end = len(text) if end < 0 else end
            out[-1].nested.append(text[i + 1:end])
            word = (word or "") + "$()"
            i = end
        elif c == '"':
            quote = "" if quote else '"'
            word = word or ""
        elif quote:
            word = (word or "") + c
        elif c == "'":
            quote, word = "'", word or ""
        elif c == "#" and word is None:
            end = text.find("\n", i)
            i = (len(text) if end < 0 else end) - 1
        elif c in "<>" or two == "&>":
            if word is not None and word.isdigit():
                word = None
            end_word()
            while i < len(text) and text[i] in "<>&|":
                i += 1
            redirect = True
            continue
        elif c in ";|&\n()":
            end_word()
            redirect = False
            pipe = c == "|" and two != "||"
            while i + 1 < len(text) and text[i + 1] in ";|&":
                i += 1
            if out[-1].words or out[-1].nested or out[-1].redirects:
                out.append(Simple(piped=pipe))
        elif c.isspace():
            end_word()
        else:
            word = (word or "") + c
        i += 1
    end_word()
    return out


def _flags(args: list[str]) -> tuple[set[str], list[str]]:
    """Short letters and long names of the options, and the remaining words."""
    flags: set[str] = set()
    rest: list[str] = []
    for n, a in enumerate(args):
        if a == "--":
            return flags, rest + args[n + 1:]
        if a.startswith("--"):
            flags.add(a.split("=")[0])
        elif a.startswith("-") and len(a) > 1:
            flags.update(a[1:])
        else:
            rest.append(a)
    return flags, rest


def _unwrap(words: list[str]) -> list[str]:
    """Drop assignments, keywords and wrappers such as env, nohup or xargs."""
    words = list(words)
    while words:
        name = os.path.basename(words[0])
        if words[0] in KEYWORDS or re.match(r"^[A-Za-z_]\w*\+?=", words[0]):
            words.pop(0)
        elif name in WRAPPERS:
            words.pop(0)
            if name == "command" and words and words[0] in ("-v", "-V"):
                return []
            while words and (words[0].startswith("-") or (name == "env" and "=" in words[0])):
                opt = words.pop(0)
                if len(opt) == 2 and opt[1] in WRAPPERS[name] and words:
                    words.pop(0)
            if name in ("timeout", "gtimeout") and words:
                words.pop(0)
        else:
            break
    return words


def _git_danger(args: list[str]) -> str | None:
    while args and args[0].startswith("-"):
        opt = args.pop(0)
        if opt in ("-C", "-c", "--git-dir", "--work-tree", "--namespace") and args:
            args.pop(0)
    if not args:
        return None
    sub, rest = args[0], args[1:]
    flags, _ = _flags(rest)
    if sub == "push" and not flags & {"n", "--dry-run"}:
        return "git push"
    if sub == "reset" and "--hard" in flags:
        return "git reset --hard discards changes"
    if sub == "restore" and not ("--staged" in flags or "S" in flags) or (
            sub == "restore" and flags & {"--worktree", "W"}):
        return "git restore discards changes"
    if sub == "checkout" and ("--" in rest or "." in rest or flags & {"f", "--force"}):
        return "git checkout discards changes"
    if sub == "clean" and not flags & {"n", "--dry-run"}:
        return "git clean deletes files"
    return None


def _word_danger(words: list[str]) -> str | None:
    words = _unwrap(words)
    if not words:
        return None
    name, args = os.path.basename(words[0]), words[1:]
    flags, rest = _flags(args)
    first = rest[0] if rest else ""
    if name in ("sudo", "doas", "su"):
        return f"{name} runs as another user"
    if name == "rm" and flags & {"r", "R", "f", "--recursive", "--force"}:
        return "recursive or forced delete"
    if name == "find":
        if "-delete" in args:
            return "find -delete"
        for n, a in enumerate(args):
            if a in ("-exec", "-execdir", "-ok", "-okdir"):
                if os.path.basename((args[n + 1:] or [""])[0]) == "rm":
                    return "recursive or forced delete"
                if why := _word_danger([w for w in args[n + 1:] if w not in (";", "+")]):
                    return why
    if name == "dd" and any(a.startswith("of=/dev/") and a not in ("of=/dev/null", "of=/dev/stdout") for a in args):
        return "writes to a disk device"
    if re.match(r"mkfs|newfs", name) or name in ("fdisk", "gpt", "asr") and args:
        return f"{name} changes disks"
    if name == "diskutil" and any(re.match(r"(?i)erase|partition|zero|random|secureErase|delete|reformat|resize", a)
                                  for a in rest[:2]):
        return "diskutil changes disks"
    if name == "git":
        return _git_danger(list(args))
    if name in ("chmod", "chown", "chgrp") and flags & {"R", "--recursive"}:
        return f"recursive {name}"
    if name in ("kill", "pkill", "killall") and args and args[0] not in ("-0", "-l", "-L"):
        return f"{name} stops processes"
    if name in ("shutdown", "reboot", "halt"):
        return f"{name} stops this machine"
    if name == "launchctl" and first in ("unload", "bootout", "remove", "disable", "kill", "stop"):
        return f"launchctl {first}"
    if (name == "ollama" and first == "stop" or name == "brew" and rest[:2] == ["services", "stop"]
            or name == "lms" and (first == "unload" or rest[:2] == ["server", "stop"])):
        return "stops a model server"
    if name in SHELLS and "c" in flags or name == "eval":
        script = " ".join(args) if name == "eval" else (rest or [""])[0]
        return danger(script)
    if name == "ssh" and len(rest) > 1:
        return danger(" ".join(rest[1:]))
    return None


def _downloads(script: str) -> bool:
    return any((w := _unwrap(s.words)) and os.path.basename(w[0]) in ("curl", "wget") for s in split_shell(script))


def danger(command: str, depth: int = 0) -> str | None:
    """Why guard mode should ask about this command, or None."""
    if depth > 8:
        return "deeply nested command"
    bodies: list[str] = []

    def heredoc(match: re.Match) -> str:
        line = command[command.rfind("\n", 0, match.start()) + 1: match.start()] + match.group(3)
        if any((w := _unwrap(s.words)) and os.path.basename(w[0]) in SHELLS | {"sudo", "ssh"}
               for s in split_shell(line)):
            bodies.append(match.group(4))
        elif not match.group(1):  # unquoted heredocs still expand $(...)
            bodies.extend(n for s in split_shell('"' + match.group(4).replace('"', "") + '"') for n in s.nested)
        return match.group(3) + "\n"

    parts = split_shell(HEREDOC_RE.sub(heredoc, command))
    fetched = False
    for part in parts:
        words = _unwrap(part.words)
        name = os.path.basename(words[0]) if words else ""
        fetched = fetched and part.piped
        if why := _word_danger(part.words):
            return why
        for target in part.redirects:
            if re.match(r"/dev/r?(disk|sd|nvme)", target):
                return "writes to a disk device"
        bare_interpreter = re.match(r"python[\d.]*$|perl$|ruby$|node$", name) and words[1:] in ([], ["-"])
        runs_input = name in SHELLS or name in ("eval", "source", ".") or bare_interpreter
        if runs_input and (fetched or any(_downloads(n) for n in part.nested)):
            return "runs a downloaded script"
        fetched = fetched or name in ("curl", "wget")
        for script in part.nested:
            if why := danger(script, depth + 1):
                return why
    for body in bodies:
        if why := danger(body, depth + 1):
            return why
    return None


def outside(path: str, cwd: str) -> bool:
    real, root = os.path.realpath(path), os.path.realpath(cwd)
    return real != root and not real.startswith(root.rstrip("/") + "/")


# ---------------------------------------------------------------- sessions

def session_dir(cwd: str) -> Path:
    real = os.path.realpath(cwd)
    slug = re.sub(r"[^\w.-]+", "-", real).strip("-")[-120:] or "root"
    return DATA_DIR / "sessions" / f"{slug}-{hashlib.sha1(real.encode()).hexdigest()[:6]}"


class Session:
    """A tree of entries. Every line is appended; nothing is ever rewritten."""

    def __init__(self, cwd: str, save: bool = True, path: Path | None = None):
        self.cwd, self.path = cwd, path
        self.entries: dict[str, dict] = {}
        self.head: str | None = None
        self.system = ""
        self.started = False
        self._file = None
        self._lock = threading.RLock()
        if path:
            self._load()
        elif save:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self.path = session_dir(cwd) / f"{stamp}-{uuid.uuid4().hex[:6]}.jsonl"

    def _load(self) -> None:
        for line in self.path.read_bytes().split(b"\n"):
            try:
                rec = json.loads(line)
                kind = rec["type"]
                if kind == "leaf":
                    self.head = rec["id"] if rec["id"] in self.entries else None
                elif kind == "system":
                    self.system = rec["text"]
                elif kind in ("message", "compact"):
                    self.entries[rec["id"]] = rec
                    self.head = rec["id"]
            except (ValueError, KeyError, TypeError):
                continue  # blank, torn or foreign line
        self.started = True

    def _append(self, rec: dict) -> None:
        if not self.path:
            return
        with self._lock:
            if self._file is None:
                self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
                self._file = os.fdopen(fd, "ab")
                size = os.fstat(fd).st_size
                if size and os.pread(fd, 1, size - 1) != b"\n":
                    self._file.write(b"\n")  # close a torn last line first
                if not size:
                    self._file.write(json.dumps({"type": "session", "cwd": self.cwd, "created": time.time()})
                                     .encode() + b"\n")
            self._file.write(json.dumps(rec, ensure_ascii=False).encode("utf-8", "replace") + b"\n")
            self._file.flush()

    def set_system(self, text: str) -> None:
        self.system = text
        if self.started:
            self._append({"type": "system", "text": text})

    def _add(self, rec: dict) -> dict:
        with self._lock:
            if not self.started:  # nothing is written until there is something to keep
                self.started = True
                self._append({"type": "system", "text": self.system})
            rec = {**rec, "id": uuid.uuid4().hex[:12], "parent": self.head, "ts": round(time.time(), 3)}
            self.entries[rec["id"]] = rec
            self.head = rec["id"]
            self._append(rec)
            return rec

    def add(self, message: dict) -> dict:
        return self._add({"type": "message", "message": message})

    def compact(self, summary: str, keep: str | None) -> dict:
        return self._add({"type": "compact", "summary": summary, "keep": keep})

    def move(self, target: str | None) -> None:
        self.head = target
        if self.started:
            self._append({"type": "leaf", "id": target})

    def chain(self, head: str | None = None) -> list[dict]:
        out, at = [], head or self.head
        while at and at in self.entries:
            out.append(self.entries[at])
            at = self.entries[at]["parent"]
        return out[::-1]

    def context(self) -> list[tuple[str | None, dict]]:
        """(entry id, message) pairs the model should see, after the latest compaction."""
        chain = self.chain()
        cut = next((n for n in range(len(chain) - 1, -1, -1) if chain[n]["type"] == "compact"), None)
        if cut is None:
            return [(e["id"], e["message"]) for e in chain]
        mark = chain[cut]
        out = [(mark["id"], {"role": "user", "content": SUMMARY_HEAD + mark["summary"]})]
        keeping = False
        for n, e in enumerate(chain):
            keeping = keeping or e["id"] == mark["keep"] or n > cut
            if keeping and e["type"] == "message":
                out.append((e["id"], e["message"]))
        return out

    def user_entries(self) -> list[dict]:
        return [e for e in self.entries.values() if e["type"] == "message" and e["message"]["role"] == "user"]

    def title(self) -> str:
        users = self.user_entries()
        return one_line(content_text(users[0]["message"]["content"]), 70) if users else "(empty)"

    def tip(self, entry_id: str) -> str:
        """Newest entry at or below this one."""
        below, best = {entry_id}, entry_id
        for e in self.entries.values():  # insertion order: parents come first
            if e["parent"] in below:
                below.add(e["id"])
                best = e["id"]
        return best

    def tree(self) -> str:
        users, active = self.user_entries(), {e["id"] for e in self.chain()}
        ids = {e["id"] for e in users}
        kids: dict[str | None, list[tuple[int, dict]]] = collections.defaultdict(list)
        for n, e in enumerate(users, 1):
            up = e["parent"]
            while up and up not in ids:
                up = self.entries[up]["parent"] if up in self.entries else None
            kids[up].append((n, e))
        lines = []
        stack = [(item, 0) for item in reversed(kids[None])]
        while stack:
            (n, e), depth = stack.pop()
            mark = "*" if e["id"] in active else " "
            lines.append(f"{mark}{n:>3} {'  ' * depth}{one_line(content_text(e['message']['content']), 80)}")
            children = kids[e["id"]]
            stack += [(item, depth + (len(children) > 1)) for item in reversed(children)]
        return "\n".join(lines) or "(empty)"


def list_sessions(cwd: str) -> list[Path]:
    return sorted(session_dir(cwd).glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)


def describe_sessions(cwd: str, limit: int = 20) -> str:
    rows = []
    for n, path in enumerate(list_sessions(cwd)[:limit], 1):
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))
        rows.append(f"{n:>3}  {when}  {Session(cwd, path=path).title()}")
    return "\n".join(rows) or "no sessions for this directory"


def open_session(cwd: str, n: int) -> Session:
    paths = list_sessions(cwd)
    if not 1 <= n <= len(paths):
        raise RigError(f"no session {n}; there are {len(paths)} here")
    return Session(cwd, path=paths[n - 1])


# ---------------------------------------------------------------- configuration

def load_config() -> dict:
    cfg = dict(DEFAULTS)
    path = CONFIG_DIR / "config.json"
    if path.exists():
        try:
            user = json.loads(path.read_text())
        except ValueError as exc:
            raise RigError(f"{path}: {exc}") from exc
        if not isinstance(user, dict) or (bad := set(user) - set(DEFAULTS)):
            raise RigError(f"{path}: " + (f"unknown settings: {', '.join(sorted(bad))}"
                                          if isinstance(user, dict) else "must be a JSON object"))
        cfg.update(user)
    if cfg["think"] not in THINK_LEVELS or cfg["approval"] not in APPROVAL_MODES:
        raise RigError(f"{path}: think must be one of {THINK_LEVELS}, approval one of {APPROVAL_MODES}")
    if not isinstance(cfg["save"], bool):
        raise RigError(f"{path}: save must be true or false")
    for pattern in cfg["guard_extra"]:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise RigError(f"{path}: guard_extra {pattern!r}: {exc}") from exc
    return cfg


def front_matter(text: str) -> tuple[dict[str, str], str]:
    match = re.match(r"---[ \t]*\n(.*?)\n---[ \t]*(?:\n|$)", text, re.S)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    key = ""
    for line in match.group(1).split("\n"):
        if found := re.match(r"([\w-]+):\s*(.*)", line):
            key, value = found.groups()
            meta[key] = "" if value in ("|", ">", "|-", ">-") else value.strip("\"'")
        elif key and line.strip():
            meta[key] = (meta[key] + " " + line.strip()).strip()
    return meta, text[match.end():]


def load_prompts(cwd: str) -> dict[str, str]:
    found = {}
    for root in (CONFIG_DIR / "prompts", Path(cwd, ".rig/prompts")):
        for path in sorted(root.glob("*.md")):
            found[path.stem] = front_matter(path.read_text(errors="replace"))[1].strip()
    return found


def load_skills(cwd: str) -> dict[str, tuple[str, Path]]:
    found = {}
    for root in (CONFIG_DIR / "skills", Path(cwd, ".rig/skills")):
        for path in sorted(root.glob("*/SKILL.md")):
            meta, _ = front_matter(path.read_text(errors="replace"))
            found[meta.get("name") or path.parent.name] = (meta.get("description", ""), path)
    return found


def expand_prompt(template: str, args: str) -> str:
    try:
        words = shlex.split(args)
    except ValueError:
        words = args.split()

    def fill(match: re.Match) -> str:
        if match.group(1) == "ARGUMENTS":
            return args
        n = int(match.group(1))
        return words[n - 1] if 0 < n <= len(words) else ""

    text, used = re.subn(r"\$(ARGUMENTS|\d+)", fill, template)
    return text if used or not args else f"{text}\n\n{args}"


def instruction_files(cwd: str) -> list[Path]:
    files = [CONFIG_DIR / "AGENTS.md"]
    here = Path(os.path.realpath(cwd))
    for folder in [*reversed(here.parents), here]:
        files.append(next((folder / n for n in ("AGENTS.md", "CLAUDE.md") if (folder / n).is_file()), folder / "-"))
    return [f for f in files if f.is_file()]


SYSTEM = """You are rig, a coding agent working in the user's terminal through the tools provided.

- Look before you change: read the relevant files first, and use bash with rg, grep, find or ls to search.
- Prefer edit for changes to existing files and write for new ones. Do not use bash to edit files.
- Make the smallest change that does the job and follow the style already there.
- Check your work by running it or its tests when you can, and say plainly what you did not check.
- If a call is refused, do not look for another way to do the same thing.
- Keep replies short. When the task is done, say what changed and stop."""

SUMMARY_HEAD = "[The earlier conversation was compacted. Handover summary; carry on from here.]\n\n"

SUMMARY_ASK = """Context is nearly full, so this conversation is about to be replaced by a summary. Do not call any \
tools. Write a handover for whoever continues, using these headings:

Goal: what the user wants
Constraints: requirements, preferences and refusals the user stated
Done: what has been changed or found, with exact file paths
Key facts: commands, names, values and errors that will be needed again
Next steps: what remains, in order

Be specific and brief."""


def build_system(cwd: str) -> str:
    custom = CONFIG_DIR / "SYSTEM.md"
    parts = [custom.read_text(errors="replace").strip() if custom.is_file() else SYSTEM]
    parts.append(f"Working directory: {cwd}\nPlatform: {sys.platform}\nDate: {datetime.date.today().isoformat()}")
    if skills := load_skills(cwd):
        rows = "\n".join(f"- {name}: {desc} ({path})" for name, (desc, path) in sorted(skills.items()))
        parts.append("Skills are extra instructions. When one fits the task, read its file first:\n" + rows)
    for path in instruction_files(cwd):
        parts.append(f"# Instructions from {path}\n\n{path.read_text(errors='replace').strip()}")
    return clean("\n\n".join(parts))


class Extensions:
    """What extensions/*.py in the user's own config directory registered. This object is `rig` in setup(rig)."""

    def __init__(self, cwd: str, config: dict, notify: Callable[[str], None]):
        self.cwd, self.config, self.notify = cwd, config, notify
        self.tools: dict[str, Tool] = {}
        self.commands: dict[str, tuple[Callable, str]] = {}
        self.hooks: dict[str, list[Callable]] = {"tool_call": [], "tool_result": [], "turn_end": []}

    def tool(self, name: str, description: str, parameters: dict, func: Callable) -> None:
        if name in {t.name for t in BUILTIN_TOOLS}:
            raise RigError(f"tool {name!r} is built in")
        if "type" not in parameters:
            parameters = {"type": "object", "properties": parameters, "required": list(parameters)}
        self.tools[name] = Tool(name, description, parameters, func)

    def command(self, name: str, func: Callable, help: str = "") -> None:
        self.commands[name.lstrip("/")] = (func, help)

    def on(self, event: str, func: Callable) -> None:
        if event not in self.hooks:
            raise RigError(f"unknown event {event!r}; use {', '.join(self.hooks)}")
        self.hooks[event].append(func)

    def fire(self, event: str, data: dict) -> list[Any]:
        out = []
        for func in self.hooks[event]:
            try:
                out.append(func(data))
            except Exception as exc:
                self.notify(f"extension error in {event}: {type(exc).__name__}: {exc}")
        return out

    def load(self) -> Extensions:
        for path in sorted((CONFIG_DIR / "extensions").glob("*.py")):
            try:
                spec = importlib.util.spec_from_file_location("rig_ext_" + re.sub(r"\W", "_", path.stem), path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                module.setup(self)
            except Exception as exc:
                self.notify(f"extension {path.name} failed: {type(exc).__name__}: {exc}")
        return self


# ---------------------------------------------------------------- agent

class UI:
    """What the agent tells its front end. The base class is silent and refuses every approval."""

    def text(self, delta: str) -> None: ...
    def thinking(self, delta: str) -> None: ...
    def end_message(self, message: dict) -> None: ...
    def tool_start(self, name: str, args: dict) -> None: ...
    def tool_end(self, name: str, result: Result) -> None: ...
    def user(self, text: str) -> None: ...
    def notice(self, text: str) -> None: ...
    def error(self, text: str) -> None: ...

    def confirm(self, name: str, args: dict, reason: str, abort: Abort) -> tuple[bool, str]:
        return False, "nobody is present to approve it"


def user_message(text: str, images: list[str] | None = None) -> dict:
    text = clean(text)
    if not images:
        return {"role": "user", "content": text}
    parts: list[dict] = [{"type": "text", "text": text}] if text else []
    return {"role": "user", "content": parts + [{"type": "image_url", "image_url": {"url": u}} for u in images]}


def merge_messages(messages: list[dict], vision: bool) -> list[dict]:
    """Join consecutive user messages (some templates insist on alternation). Never touches the originals."""
    out: list[dict] = []
    for msg in messages:
        if msg["role"] == "user" and isinstance(msg["content"], list) and not vision:
            msg = {**msg, "content": "\n".join(p.get("text", "[image omitted]") for p in msg["content"])}
        if out and msg["role"] == "user" == out[-1]["role"]:
            a, b = out[-1]["content"], msg["content"]
            if isinstance(a, str) and isinstance(b, str):
                joined: Any = a + "\n\n" + b
            else:
                joined = [p for c in (a, b) for p in (c if isinstance(c, list) else [{"type": "text", "text": c}])]
            out[-1] = {"role": "user", "content": joined}
        else:
            out.append(msg)
    return out


class Agent:
    def __init__(self, cfg: dict, model: Model, session: Session, ui: UI, cwd: str):
        self.cfg, self.model, self.session, self.ui, self.cwd = cfg, model, session, ui, cwd
        self.think, self.approval = cfg["think"], cfg["approval"]
        self.ext = Extensions(cwd, cfg, ui.notice).load()
        self.abort = Abort()
        self.lock = threading.RLock()
        self.running = False
        self.steer: collections.deque[dict] = collections.deque()   # delivered after the current step
        self.later: collections.deque[dict] = collections.deque()   # delivered when the agent would stop
        self.speed = 0.0
        self.last_error = ""
        self._counted: tuple[str | None, int] = (None, 0)           # (entry id, tokens up to and including it)
        if not session.system:
            session.set_system(build_system(cwd))

    # ---- context accounting

    @property
    def tools(self) -> dict[str, Tool]:
        return {t.name: t for t in BUILTIN_TOOLS} | self.ext.tools

    def reset_count(self) -> None:
        self._counted = (None, 0)

    def used(self) -> int:
        """Tokens in the context: the server's own count plus an estimate of what came after it."""
        pairs = self.session.context()
        at, tokens = self._counted
        for n, (eid, _) in enumerate(pairs):
            if at is not None and eid == at:
                return tokens + sum(estimate(m) for _, m in pairs[n + 1:])
        overhead = len(self.session.system) + len(json.dumps([t.schema() for t in self.tools.values()]))
        return int(overhead / 3.5) + sum(estimate(m) for _, m in pairs)

    def reserve(self) -> int:
        return min(16384, self.model.ctx // 4)

    # ---- requests

    def request(self, messages: list[dict]) -> dict:
        body: dict[str, Any] = {
            "model": self.model.id,
            "messages": merge_messages([{"role": "system", "content": self.session.system}] + messages,
                                       self.model.vision),
            "tools": [t.schema() for t in self.tools.values()],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.cfg["max_tokens"]:
            body["max_tokens"] = self.cfg["max_tokens"]
        elif self.model.server.kind == "mlx":  # its own default is only 512
            body["max_tokens"] = max(1024, min(32768, self.model.ctx - self.used()))
        if self.think != "default":
            effort = "low" if self.think == "off" else self.think
            body["chat_template_kwargs"] = {"enable_thinking": self.think != "off", "reasoning_effort": effort}
            if self.model.server.kind == "ollama":  # ignores chat_template_kwargs, reads this
                body["reasoning_effort"] = "none" if self.think == "off" else self.think
        return body

    def complete(self, messages: list[dict], show: bool = True) -> tuple[dict, str]:
        """One streamed response as (assistant message, finish reason). Partial text survives an abort."""
        text: list[str] = []
        thoughts: list[str] = []
        key = "reasoning_content"
        calls: list[dict] = []
        slots: dict[Any, dict] = {}
        finish, usage, timings = "", {}, {}
        first = 0.0
        body = self.request(messages)
        before = self.used()
        try:
            done = False
            for event in self.model.server.stream(body, self.abort, self.cfg["read_timeout"]):
                if event is None:
                    done = True
                    break
                usage, timings = event.get("usage") or usage, event.get("timings") or timings
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    finish = choice.get("finish_reason") or finish
                    for name in ("reasoning_content", "reasoning"):
                        if isinstance(delta.get(name), str) and delta[name]:
                            first = first or time.monotonic()
                            key = name
                            thoughts.append(delta[name])
                            if show:
                                self.ui.thinking(delta[name])
                            break
                    if delta.get("content"):
                        first = first or time.monotonic()
                        text.append(delta["content"])
                        if show:
                            self.ui.text(delta["content"])
                    for part in delta.get("tool_calls") or []:
                        first = first or time.monotonic()
                        self._collect_call(part, calls, slots)
            if not done and not finish:
                raise ServerError(f"{self.model.server.label} closed the stream before finishing")
        except Aborted:
            partial = {"role": "assistant", "content": clean("".join(text))}
            if show and visible(partial["content"]):
                self.session.add(partial)
                self.ui.end_message(partial)
            raise
        message: dict[str, Any] = {"role": "assistant", "content": clean("".join(text))}
        if thoughts:
            message[key] = clean("".join(thoughts))
        if calls:
            message["tool_calls"] = calls
        self._note_usage(usage, timings, first, before, message)
        return message, finish

    @staticmethod
    def _collect_call(part: dict, calls: list[dict], slots: dict) -> None:
        func = part.get("function") or {}
        index, cid = part.get("index"), part.get("id")
        slot = slots.get(index) if index is not None else None
        if slot is None and index is None and not func.get("name") and calls:
            slot = calls[-1]
        if slot is not None and func.get("name") and cid and slot["id"] and cid != slot["id"]:
            slot = None  # a new call reusing the same index
        if slot is None:
            slot = {"id": cid or "", "type": "function", "function": {"name": "", "arguments": ""}}
            calls.append(slot)
            if index is not None:
                slots[index] = slot
        slot["id"] = slot["id"] or cid or ""
        slot["function"]["name"] = slot["function"]["name"] or func.get("name") or ""
        args = func.get("arguments")
        if args:
            slot["function"]["arguments"] += args if isinstance(args, str) else json.dumps(args)

    def _note_usage(self, usage: dict, timings: dict, first: float, before: int, message: dict) -> None:
        prompt, made = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
        if prompt < before * 0.4:  # missing, or an old mlx_lm counting only the uncached part
            prompt = before
        self._usage = prompt + (made or estimate(message))
        if timings.get("predicted_per_second"):
            self.speed = timings["predicted_per_second"]
        elif made > 1 and first and time.monotonic() > first:
            self.speed = made / (time.monotonic() - first)

    # ---- compaction

    def compact(self, force: bool = False) -> bool:
        pairs = self.session.context()
        chain = self.session.chain()
        if not pairs or chain[-1]["type"] == "compact":
            return False
        keep_budget = min(20000, self.model.ctx // 4)
        cut, total = len(pairs), 0
        for n in range(len(pairs) - 1, 0, -1):
            total += estimate(pairs[n][1])
            if total > keep_budget:
                break
            if pairs[n][1]["role"] != "tool":  # never start with a result whose call is gone
                cut = n
        if cut == len(pairs) and pairs[-1][1]["role"] == "user":
            cut -= 1  # the message being answered has to stay
        if cut < 1 or (cut == 1 and not force):
            if not force:
                return False
            cut = len(pairs)
        self.ui.notice("compacting the conversation…")
        ask = {"role": "user", "content": SUMMARY_ASK}
        messages = self._fit([m for _, m in pairs], self.model.ctx - self.reserve() // 2) + [ask]
        summary = ""
        for _ in range(2):
            reply, _ = self.complete(messages, show=False)
            summary = visible(reply["content"])
            if summary:
                break
            messages[-1] = {"role": "user", "content": SUMMARY_ASK + "\n\nReply with the handover as plain text only."}
        if not summary:
            raise RigError("compaction failed: the model returned no summary")
        self.session.compact(summary, pairs[cut][0] if cut < len(pairs) else None)
        self.reset_count()
        self.ui.notice(f"compacted: about {kilo(self.used())} tokens of context now")
        return True

    def _fit(self, messages: list[dict], room: int) -> list[dict]:
        """Shorten the longest texts of a copy until it fits; normally changes nothing."""
        messages = list(messages)
        over = self.used() - room
        while over > 0:
            n = max(range(len(messages)), key=lambda i: len(content_text(messages[i].get("content"))))
            text = content_text(messages[n]["content"])
            if len(text) < 2000:
                break
            half = max(500, (len(text) - int(over * 3.5)) // 2) if len(text) > over * 3.5 else len(text) // 4
            messages[n] = {**messages[n], "content": f"{text[:half]}\n[… cut …]\n{text[-half:]}"}
            over -= int((len(text) - 2 * half) / 3.5) or over
        return messages

    # ---- queue and lifecycle

    def submit(self, message: dict, later: bool = False) -> bool:
        """True if the caller must now start run(); False if the message was queued."""
        with self.lock:
            if self.running:
                (self.later if later else self.steer).append(message)
                return False
            self.running = True
            self.abort = Abort()
            self.session.add(message)
            return True

    def begin(self) -> bool:
        """Claim the agent for something other than a user message."""
        with self.lock:
            if self.running:
                return False
            self.running = True
            self.abort = Abort()
            return True

    def finish(self) -> None:
        with self.lock:
            self.running = False

    def stop(self) -> list[dict]:
        """Abort and hand back everything still queued."""
        with self.lock:
            queued = [*self.steer, *self.later]
            self.steer.clear()
            self.later.clear()
            self.abort.set()
        return queued

    def _deliver(self, queue: collections.deque[dict], everything: bool) -> bool:
        with self.lock:
            sent = False
            while queue and not self.abort.is_set():
                msg = queue.popleft()
                self.session.add(msg)
                self.ui.user(content_text(msg["content"]))
                sent = True
                if not everything:
                    break
            return sent

    def run(self) -> bool:
        """Work until there is nothing left to do. True if it ended normally."""
        self.last_error = ""
        try:
            self._loop()
            return True
        except (Aborted, KeyboardInterrupt) as exc:
            self.last_error = "aborted"
            self.ui.notice("aborted")
            if isinstance(exc, KeyboardInterrupt):
                raise
        except (RigError, OSError) as exc:
            self.last_error = str(exc)
            self.ui.error(self.last_error)
        except Exception as exc:
            self.last_error = f"internal error: {type(exc).__name__}: {exc}"
            self.ui.error(self.last_error + "\n" + traceback.format_exc(limit=-4))
        finally:
            self._repair()
            self.finish()
        return False

    def _repair(self) -> None:
        """Give unanswered tool calls a result, so the history stays valid after an interruption."""
        chain = [e for e in self.session.chain() if e["type"] == "message"]
        answered = set()
        for e in reversed(chain):
            msg = e["message"]
            if msg["role"] == "tool":
                answered.add(msg["tool_call_id"])
            elif msg["role"] == "assistant":
                for call in msg.get("tool_calls") or []:
                    if call["id"] not in answered:
                        self.session.add({"role": "tool", "tool_call_id": call["id"],
                                          "name": call["function"]["name"], "content": "Not run: interrupted."})
                return

    def _loop(self) -> None:
        nudged = retried = False
        repeats: dict[str, Any] = {"call": None, "calls": 0, "step": None, "steps": 0}
        while True:
            self._deliver(self.steer, True)
            if self.model.ctx - self.used() < self.reserve():
                self.compact()
            try:
                message, finish = self.complete([m for _, m in self.session.context()])
            except ServerError as exc:
                if exc.overflow and not retried and self.compact(force=True):
                    retried = True
                    continue
                raise
            retried = False
            if refresh_context(self.model, self.cfg):
                self.ui.notice(f"{self.model.name} is running with {self.model.ctx} tokens of context")
            calls = message.get("tool_calls") or []
            errors = self._normalise_calls(calls)
            blank = not calls and not visible(message["content"])
            if not blank or message.get("reasoning_content") or message.get("reasoning"):
                entry = self.session.add(message)
                self._counted = (entry["id"], self._usage)
            self.ui.end_message(message)
            if self.abort.is_set():
                raise Aborted()
            if finish == "length":
                self.ui.notice("the response hit its token limit")
            if calls:
                self._run_calls(calls, errors, repeats)
                continue
            if blank and not nudged:
                nudged = True
                self.session.add(user_message("Your last response was empty. Continue the task, or give your answer."))
                continue
            if blank:
                self.ui.notice("the model returned nothing")
            self.ext.fire("turn_end", {"messages": [m for _, m in self.session.context()]})
            with self.lock:
                if self._deliver(self.steer, True) or self._deliver(self.later, False):
                    nudged = False
                    continue
                self.running = False  # under the lock, so a message sent now starts a new run
                return

    def _normalise_calls(self, calls: list[dict]) -> list[str]:
        """Make calls safe to store: valid JSON arguments, a name, and an id unique in the conversation."""
        seen = {c["id"] for _, m in self.session.context() for c in m.get("tool_calls") or []}
        errors = []
        for call in calls:
            args, error = parse_arguments(call["function"]["arguments"])
            call["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
            call["function"]["name"] = clean(call["function"]["name"]) or "unknown"
            if not call["id"] or call["id"] in seen:
                call["id"] = "call_" + uuid.uuid4().hex[:12]
            seen.add(call["id"])
            errors.append(error)
        return errors

    def _run_calls(self, calls: list[dict], errors: list[str], repeats: dict) -> None:
        images: list[str] = []
        step = [(c["function"]["name"], c["function"]["arguments"]) for c in calls]
        repeats["steps"] = repeats["steps"] + 1 if step == repeats["step"] else 1
        repeats["step"] = step
        halt = False
        for call, error, sig in zip(calls, errors, step, strict=True):
            repeats["calls"] = repeats["calls"] + 1 if sig == repeats["call"] else 1
            repeats["call"] = sig
            count = max(repeats["calls"], repeats["steps"])
            name = call["function"]["name"]
            if halt or count >= 5:
                halt = True
                result = Result("Stopped: this exact call was made 5 times in a row.", True)
            elif self.abort.is_set():
                result = Result("Not run: aborted by the user.", True)
            else:
                result = Result(error, True) if error else self.execute(name, json.loads(sig[1]))
                if count >= 3:
                    result.text += (f"\n[Warning: you have made this exact call {count} times in a row. "
                                    "Repeating it will not help; try something different.]")
            if error:
                self.ui.tool_start(name, {})
            self.ui.tool_end(name, result)
            images += result.images
            self.session.add({"role": "tool", "tool_call_id": call["id"], "name": name,
                              "content": clean(result.text)})
        if images:  # not every server accepts images inside tool results
            self.session.add(user_message("Images from the tool results above:", images))
        if self.abort.is_set():
            raise Aborted()
        if halt:
            raise RigError("stopped: the model made the same tool call 5 times in a row")

    # ---- tools

    def why_ask(self, name: str, args: dict) -> str | None:
        """Reason this call needs approval in the current mode, or None."""
        if self.approval == "yolo" or name == "read":
            return None
        why = None
        if name == "bash":
            why = danger(args["command"]) or next(
                (f"matches {p}" for p in self.cfg["guard_extra"] if re.search(p, args["command"])), None)
        elif name in ("write", "edit"):
            path = os.path.join(self.cwd, os.path.expanduser(args["path"]))
            why = "outside the working directory" if outside(path, self.cwd) else None
        return why or ("ask mode" if self.approval == "ask" else None)

    def execute(self, name: str, args: dict) -> Result:
        tool = self.tools.get(name)
        if not tool:
            return Result(f"Unknown tool {name!r}. Available: {', '.join(self.tools)}.", True)
        args, problem = check_arguments(tool.parameters, args)
        self.ui.tool_start(name, args)
        if problem:
            return Result(problem, True)
        for answer in self.ext.fire("tool_call", {"name": name, "args": args}):
            if isinstance(answer, dict) and answer.get("block"):
                return Result(f"Blocked by an extension: {answer['block']}", True)
            if isinstance(answer, dict) and isinstance(answer.get("args"), dict):
                args, problem = check_arguments(tool.parameters, answer["args"])
                if problem:
                    return Result(f"An extension produced bad arguments. {problem}", True)
        if why := self.why_ask(name, args):
            allowed, reason = self.ui.confirm(name, args, why, self.abort)
            if not allowed:
                return Result(f"Refused ({why})" + (f": {reason}" if reason else "") + ". Do not work around this or "
                              "try to get the same effect another way. Do something else, or explain and stop.", True)
        try:
            if tool.builtin:
                result = tool.func(ToolEnv(self.cwd, self.model.ctx, self.model.vision, self.abort), **args)
            else:
                value = tool.func(**args)
                result = value if isinstance(value, Result) else Result(
                    value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str))
                result.text = self._cap(result.text)
        except Exception as exc:
            result = Result(f"{type(exc).__name__}: {exc}", True)
        for answer in self.ext.fire("tool_result", {"name": name, "args": args, "result": result.text,
                                                    "error": result.error}):
            if isinstance(answer, str):
                result.text = self._cap(answer)
        return result

    def _cap(self, text: str) -> str:
        limit = min(MAX_BYTES, self.model.ctx * 9 // 8)
        return text if len(text) <= limit else text[:limit] + "\n[Output cut]"


# ---------------------------------------------------------------- terminal front ends

def describe_call(name: str, args: dict) -> str:
    if name == "bash":
        extra = f"  (timeout {args['timeout']}s)" if "timeout" in args else ""
        return "$ " + strip_controls(str(args.get("command", ""))) + extra
    if name in ("read", "edit", "write"):
        extra = f":{args['offset']}" if args.get("offset") else ""
        return f"{name} {strip_controls(str(args.get('path', '')))}{extra}"
    return f"{name} {one_line(json.dumps(args, ensure_ascii=False), 200)}"


def colour_diff(diff: str, limit: int = 80) -> str:
    out = []
    lines = strip_controls(diff).split("\n")
    for n, line in enumerate(lines[:limit]):
        if n < 2 and line.startswith(("---", "+++")):
            continue
        code = {"+": "32", "-": "31", "@": "36"}.get(line[:1], "2")
        out.append(styled(code, line))
    if len(lines) > limit:
        out.append(styled("2", f"… {len(lines) - limit} more diff lines"))
    return "\n".join(out)


LINK = r"\[(?:\\.|[^\]\\])+\]\((?:https?|fern|file|mailto):[^\s()]*(?:\([^\s()]*\)[^\s()]*)*\)"
INLINE_RE = re.compile(rf"(`[^`]+`|{LINK})")
ITEM_RE = re.compile(r"(\s*)([-*+]|\d+[.)]) +(.*)")
RULE_RE = re.compile(r"\s*\|?[\s:|-]*-[\s:|-]*\|?\s*$")


def cells(text: str) -> int:
    """Columns the text takes on screen."""
    from prompt_toolkit.utils import get_cwidth
    return get_cwidth(ANSI_RE.sub("", text))


def wrap(text: str, width: int) -> list[str]:
    """Break between words. inline() styles each word by itself, so a break never cuts a style in two."""
    rows, used = [""], 0
    for n, word in enumerate(text.split(" ")):
        size = cells(word)
        if used and used + 1 + size > width:
            rows.append(word)
            used = size
        else:
            rows[-1] += " " * (n > 0) + word
            used += (n > 0) + size
    return rows


def inline(text: str) -> str:
    """Code, links, bold and italics."""
    def each(code: str, words: str) -> str:
        return re.sub(r"\S+", lambda m: styled(code, m.group()), words)

    parts = INLINE_RE.split(text)
    for n, part in enumerate(parts):
        if n % 2 and part[0] == "`":
            parts[n] = each("36", part[1:-1])
        elif n % 2:
            label, url = part[1:-1].split("](", 1)
            label = re.sub(r"\\(.)", r"\1", label)
            if os.environ.get("TERM_PROGRAM") == "Apple_Terminal":  # shows no links of this kind
                parts[n] = f"{label} ({url})"
            else:
                parts[n] = re.sub(r"\S+", lambda m: f"\x1b]8;;{url}\x1b\\{styled('34', m.group())}\x1b]8;;\x1b\\", label)
        else:
            part = re.sub(r"\*\*(\S(?:.*?\S)?)\*\*", lambda m: each("1", m.group(1)), part)
            parts[n] = re.sub(r"(?<![\w*])\*([^\s*](?:[^*]*[^\s*])?)\*(?![\w*])", lambda m: each("3", m.group(1)), part)
    return "".join(parts)


class Markdown:
    """Light styling, one line at a time. Table rows are held back until the table ends."""

    def __init__(self) -> None:
        self.fence = False
        self.rows: list[str] = []

    def feed(self, text: str, width: int) -> list[str]:
        if not self.fence and text.lstrip().startswith("|"):
            self.rows.append(text)
            return []
        return self.end(width) + self.line(text, width)

    def line(self, text: str, width: int) -> list[str]:
        if text.lstrip().startswith("```"):
            self.fence = not self.fence
            return [""]
        if self.fence:
            return [styled("36", text) if text else " "]  # never wrapped, so that it copies as it was
        if re.match(r"#{1,6} ", text):
            return ["", *(styled("1", row) for row in wrap(re.sub(r"[*`]", "", text.lstrip("# ")), width)), ""]
        if re.fullmatch(r"\s*([-*_])(\s*\1){2,}\s*", text):
            return [styled("2", "─" * min(width, 40))]
        first = rest = ""
        if text.startswith(">"):
            first = rest = styled("2", "│ ")
            text = text.lstrip("> ")
        elif item := ITEM_RE.match(text):
            mark = "•" if item.group(2) in "-*+" else item.group(2)
            first, text = f"{item.group(1)}{mark} ", item.group(3)
            rest = " " * len(first)
        rows = wrap(inline(text), max(20, width - cells(first)))
        return [(rest if n else first) + row for n, row in enumerate(rows)]

    def end(self, width: int) -> list[str]:
        """The table held back, laid out in columns; wide columns wrap."""
        rows, self.rows = self.rows, []
        if len(rows) < 2 or not RULE_RE.match(rows[1]):
            return rows
        table = [[c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", r.strip().removeprefix("|").removesuffix("|"))]
                 for r in rows[:1] + rows[2:]]
        count = max(map(len, table))
        table = [[inline(c) for c in row] + [""] * (count - len(row)) for row in table]
        sizes = [max(1, *(cells(row[n]) for row in table)) for n in range(count)]
        while sum(sizes) + 2 * (count - 1) > width and max(sizes) > 8:
            sizes[sizes.index(max(sizes))] -= 1
        out = [""]
        for n, row in enumerate(table):
            wrapped = [wrap(c, size) for c, size in zip(row, sizes, strict=True)]
            for k in range(max(map(len, wrapped))):
                texts = [c[k] if k < len(c) else "" for c in wrapped]
                out.append("  ".join(t + " " * (size - cells(t)) for t, size in zip(texts, sizes, strict=True)).rstrip())
            if n == 0:
                out.append(styled("2", "  ".join("─" * size for size in sizes)))
        return out + [""]


class PlainUI(UI):
    """For -p: the answer on stdout, everything else on stderr."""

    def __init__(self, quiet: bool, as_json: bool):
        self.quiet, self.as_json = quiet, as_json

    def emit(self, kind: str, **data: Any) -> None:
        if self.as_json:
            print(json.dumps({"type": kind, **data}, ensure_ascii=False), flush=True)

    def log(self, text: str) -> None:
        if not self.quiet and not self.as_json:
            print(text, file=sys.stderr, flush=True)

    def end_message(self, message: dict) -> None:
        self.emit("message", message=message)
        if message.get("tool_calls") and visible(message["content"]):
            self.log(strip_controls(visible(message["content"])))

    def tool_start(self, name: str, args: dict) -> None:
        self.emit("tool_call", name=name, args=args)
        self.log("> " + describe_call(name, args))

    def tool_end(self, name: str, result: Result) -> None:
        self.emit("tool_result", name=name, result=result.text, error=result.error)
        if result.error:
            self.log("  " + one_line(result.text, 200))

    def notice(self, text: str) -> None:
        self.emit("notice", text=text)
        self.log(f"[{text}]")

    def error(self, text: str) -> None:
        self.emit("error", text=text)
        if not self.as_json:
            print(f"rig: {text}", file=sys.stderr, flush=True)


COMMANDS = {
    "help": "show commands and keys", "model": "list models, or switch: /model <n or name>",
    "think": "thinking level: " + "|".join(THINK_LEVELS), "approve": "approval mode: " + "|".join(APPROVAL_MODES),
    "new": "start a new session", "clear": "clear the screen and start a new session",
    "resume": "list sessions, or open one: /resume <n>",
    "tree": "show branches, or go to the end of one: /tree <n>",
    "fork": "branch from before message n (files are not reverted)", "compact": "summarise older context now",
    "session": "session details", "reload": "reread config, instructions, prompts, skills and extensions",
    "quit": "leave", "exit": "leave",
}
KEYS = {
    "Enter": "send; while rig is working, steer it after the current step",
    "Alt+Enter": "queue for when it finishes", "Esc": "stop, and get queued text back",
    "Ctrl+J": "new line", "Ctrl+G": "write in your editor", "Ctrl+T": "show or hide thinking",
    "Shift+Tab": "thinking level", "Tab": "complete / and @", "Ctrl+D": "quit",
    "!cmd": "run it and show the model; !!cmd keeps it private", "@image.png": "attach an image",
}
ATTACH_RE = re.compile(r'(?<!\S)@(?:"([^"]+)"|((?:\\.|[^\s\\])+))')


def attachments(text: str, cwd: str, vision: bool) -> tuple[list[str], list[str]]:
    """(image data URLs, problems) for every @path in the text that is an image."""
    images, problems = [], []
    for quoted, bare in ATTACH_RE.findall(text):
        path = os.path.join(cwd, os.path.expanduser(quoted or re.sub(r"\\(.)", r"\1", bare)))
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as fh:
            if not image_type(fh.read(16)):
                continue
        if vision:
            images.append(load_image(path))
        else:
            problems.append(f"{os.path.basename(path)} not attached: this model cannot see images")
    return images, problems


class TUI(UI):
    def __init__(self, cfg: dict, cwd: str, models: list[Model], url: str | None):
        self.cfg, self.cwd, self.models, self.url = cfg, cwd, models, url
        self.show_thinking = cfg["show_thinking"]
        self.agent: Agent = None  # type: ignore[assignment]
        self.app: Any = None
        self.loop: Any = None  # app.loop is None between two prompts
        self.partial, self.partial_kind = "", ""
        self.md = Markdown()
        self.last = ""               # what was shown last, for the blank line between different things
        self.doing, self.since = "", 0.0
        self.pending = ""
        self.later = False
        self.inline = ""             # state of an inline <think> block: "", "maybe", "in", "out"
        self.asking: dict | None = None
        self.shells: set[Abort] = set()
        self.worker: threading.Thread | None = None
        self.stats = (0, 0.0)
        self.quit = False

    # ---- output, called from worker threads

    def show(self, text: str = "") -> None:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()

    def gap(self, kind: str) -> None:
        """One blank line between things of different kinds."""
        if self.last != kind:
            self.show()
        self.last = kind

    def now(self, doing: str) -> None:
        """What the line above the prompt says is going on, timed from when it began."""
        if doing != self.doing:
            self.doing, self.since = doing, time.monotonic()

    @property
    def width(self) -> int:
        return max(20, shutil.get_terminal_size().columns - 1)

    def redraw(self) -> None:
        if self.app:
            self.app.invalidate()

    def stream(self, kind: str, delta: str) -> None:
        if kind != self.partial_kind:
            self.flush()
            self.partial_kind = kind
        self.partial += strip_controls(delta) if "\x1b" in delta or "\r" in delta else CTRL_RE.sub("", delta)
        *lines, self.partial = self.partial.split("\n")
        for line in lines:
            self.show_line(kind, line)
        self.redraw()

    def show_line(self, kind: str, line: str) -> None:
        if kind == "text":
            self.show_text(self.md.feed(line, self.width))
        elif self.show_thinking and line.strip():
            self.gap("think")
            self.show("\n".join(styled("2;3", row) for row in wrap(line, self.width)))

    def show_text(self, rows: list[str]) -> None:
        for row in rows:
            if row:
                self.gap("text")
                self.show(row)
            elif self.last == "text":
                self.last = "blank"  # shown only if more follows

    def flush(self) -> None:
        if self.partial:
            self.show_line(self.partial_kind, self.partial)
        self.partial, self.partial_kind = "", ""

    def thinking(self, delta: str) -> None:
        self.now("thinking")
        self.stream("think", delta)

    def text(self, delta: str) -> None:
        # Servers without a reasoning parser send <think>…</think> as ordinary text.
        if self.inline != "out":
            self.pending = (self.pending if self.inline else "") + delta
            if self.inline != "in":
                head = self.pending.lstrip()
                if "<think>".startswith(head[:7]) and len(head) < 7:
                    self.inline = "maybe"
                    return
                self.inline = "in" if head.startswith("<think>") else "out"
                delta = self.pending = head[7:] if self.inline == "in" else self.pending
            if self.inline == "in":
                if "</think>" not in self.pending:
                    self.thinking(delta)
                    return
                self.inline, delta = "out", self.pending.split("</think>", 1)[1].lstrip("\n")
        if delta:
            self.now("writing")
            self.stream("text", delta)

    def end_message(self, message: dict) -> None:
        if self.inline == "maybe":
            self.stream("text", self.pending)
        self.inline = ""
        self.flush()
        self.show_text(self.md.end(self.width))
        self.md = Markdown()
        self.now("waiting for the model")
        self.count()
        self.redraw()

    def count(self) -> None:
        self.stats = (self.agent.used(), self.agent.speed)

    def tool_start(self, name: str, args: dict) -> None:
        self.flush()
        self.now("running " + name)
        self.gap("tool")
        mark, _, rest = describe_call(name, args).partition(" ")
        self.show(f"{styled('33', mark)} {rest}")

    def tool_end(self, name: str, result: Result) -> None:
        if result.diff and not result.error:
            self.show("\n".join("  " + row for row in colour_diff(result.diff).split("\n")))
        elif name == "read" and not result.error:
            self.show(styled("2", f"  {len(result.text.splitlines())} lines"))
        else:
            lines = strip_controls(result.text).split("\n")
            # A command's end matters most, another tool's beginning; errors are worth more room.
            keep, tail = 12 if result.error else 5, name == "bash" or result.error
            note = [styled("2", f"  … {len(lines) - keep} {'earlier' if tail else 'more'} lines")] if len(lines) > keep else []
            shown = [styled("31", "  " + line[:400]) if result.error else styled("2", "  " + shorten(line, self.width - 2))
                     for line in (lines[-keep:] if tail else lines[:keep])]
            self.show("\n".join(note + shown if tail else shown + note))
        self.now("waiting for the model")
        self.count()

    def user(self, text: str) -> None:
        self.flush()
        lines = strip_controls(text).split("\n")
        rows = [row for line in lines[:12] for row in wrap(line, self.width - 2)]
        self.last = ""
        self.gap("user")
        self.show("\n".join(styled("1;34", ("> " if n == 0 else "  ") + row) for n, row in enumerate(rows)))
        if len(lines) > 12:
            self.show(styled("2", f"  … {len(lines) - 12} more lines"))
        self.redraw()

    def notice(self, text: str) -> None:
        self.flush()
        self.gap("note")
        self.show(styled("2", strip_controls(text)))

    def error(self, text: str) -> None:
        self.inline = ""
        self.flush()
        self.gap("note")
        self.show(styled("31", "error: " + strip_controls(text)))

    def confirm(self, name: str, args: dict, reason: str, abort: Abort) -> tuple[bool, str]:
        self.flush()
        ask = {"why": reason, "done": threading.Event(), "answer": (False, ""), "draft": None}
        self.asking = ask
        self.loop.call_soon_threadsafe(self._stash_draft, ask)
        while not ask["done"].wait(0.1):
            if abort.is_set():
                break
        self.asking = None
        self.loop.call_soon_threadsafe(self._restore_draft, ask)
        return ask["answer"]

    def _stash_draft(self, ask: dict) -> None:
        """Whatever was being typed must not become the answer."""
        ask["draft"] = self.app.current_buffer.text
        self.app.current_buffer.reset()
        self.redraw()

    def _restore_draft(self, ask: dict) -> None:
        if ask["draft"] and not self.app.current_buffer.text:
            self.app.current_buffer.insert_text(ask["draft"])
        self.redraw()

    # ---- live area

    def prompt_message(self) -> Any:
        from prompt_toolkit.formatted_text import FormattedText
        out: list[tuple[str, str]] = []
        width, agent = self.width, self.agent
        if self.partial_kind == "text" and self.partial:
            # Links as they will look when the line is done, not their long addresses.
            text = re.sub(r"\[([^\]]+)\]\([^\s)]*\)?", r"\1", self.partial)
            out.append(("", "\n" * (self.last != "text") + "\n".join(wrap(text, width)[-8:]) + "\n"))
        out.append(("", "\n"))
        if agent.running and not self.asking:
            status = f"{self.doing} {time.monotonic() - self.since:.0f}s"
            tail = shorten(" ".join(self.partial.split()), max(10, width - len(status) - 2), True) \
                if self.partial_kind == "think" else "Esc stops"
            out.append(("class:dim", f"{status}  {tail}\n"))
        for label, queue in (("next", agent.steer), ("later", agent.later)):
            for msg in list(queue):
                out.append(("class:dim", f"{label}: {one_line(content_text(msg['content']), max(20, width - 10))}\n"))
        if self.asking:
            out.append(("class:ask", f"Allow? ({self.asking['why']})  y = yes, n = no, or type a reason to refuse\n"))
        out.append(("class:busy" if agent.running else "class:arrow", "> "))
        return FormattedText(out)

    def toolbar(self) -> Any:
        agent, (used, speed) = self.agent, self.stats
        ctx = agent.model.ctx
        home = os.path.expanduser("~")
        cwd = "~" + self.cwd[len(home):] if self.cwd.startswith(home) else self.cwd
        full = used * 100 // ctx
        before = f"{agent.model.name} · "
        after = "".join(f" · {part}" for part in (
            f"think {agent.think}" if agent.think != "default" else "", f"{speed:.0f} tok/s" if speed else "",
            agent.approval) if part) + " · "
        size = f"{kilo(used)}/{kilo(ctx)} {full}%"
        room = max(10, self.width - len(before + size + after))
        return [("", before), ("class:ask" if full >= 75 else "", size), ("", after + shorten(cwd, room, True))]

    # ---- actions

    def start(self, job: Callable[[], Any]) -> None:
        def body() -> None:
            try:
                job()
            except Exception as exc:
                self.error(f"{type(exc).__name__}: {exc}")
            finally:
                self.count()
                self.redraw()
        self.worker = threading.Thread(target=body, daemon=True)
        self.worker.start()

    def send(self, text: str, later: bool = False, typed: str = "") -> None:
        """typed: what to show instead, when a prompt or skill stands behind a short command."""
        images, problems = attachments(text, self.cwd, self.agent.model.vision)
        for problem in problems:
            self.notice(problem)
        # Shown before the worker starts, so it cannot land below the reply.
        running = self.agent.running
        if not running:
            self.user(typed or text)
            self.now("waiting for the model")
        if self.agent.submit(user_message(text, images), later):
            if running:
                self.user(typed or text)
            self.start(self.agent.run)

    def shell(self, command: str, private: bool) -> None:
        abort = Abort()
        self.shells.add(abort)
        self.last = ""
        self.gap("shell")
        self.show(styled("1;35", f"{'!!' if private else '!'} {command}"))

        def job() -> None:
            limit = min(MAX_BYTES, self.agent.model.ctx * 9 // 8)
            result = run_shell(command, self.cwd, 86400, abort, limit)
            self.shells.discard(abort)
            self.show(styled("2", result.text))
            if not private:
                msg = user_message(f"I ran this command:\n$ {command}\n\nOutput:\n{result.text}")
                with self.agent.lock:
                    if self.agent.running:
                        self.agent.steer.append(msg)
                    else:
                        self.agent.session.add(msg)
                self.count()
            self.redraw()
        threading.Thread(target=job, daemon=True).start()

    def abort_all(self) -> None:
        for abort in list(self.shells):
            abort.set()
        if self.asking:
            self.asking["done"].set()
        if self.agent.running:
            queued = self.agent.stop()
            text = "\n\n".join(content_text(m["content"]) for m in queued)
            if text:
                buf = self.app.current_buffer
                buf.text = text + ("\n\n" + buf.text if buf.text else "")
                buf.cursor_position = len(buf.text)

    def answer(self, text: str) -> None:
        ask, word = self.asking, text.strip()
        if not ask or not word:
            return
        yes = word.lower() in ("y", "yes")
        ask["answer"] = (yes, "" if yes or word.lower() in ("n", "no") else word)
        self.show(styled("2", "allowed" if yes else "refused" + (f": {word}" if ask["answer"][1] else "")))
        ask["done"].set()

    def handle(self, text: str, later: bool = False) -> None:
        """One submitted line. Runs on the UI thread, so nothing here may wait for the model."""
        if self.asking:
            return self.answer(text)
        text = text.strip()
        if not text:
            return
        if text.startswith("!"):
            private = text.startswith("!!")
            if command := text.lstrip("!").strip():
                self.shell(command, private)
            return
        match = re.match(r"/([\w:.-]+)(?:\s+(.*))?$", text, re.S)
        if not match:
            return self.send(text, later)
        name, args = match.group(1), (match.group(2) or "").strip()
        if name in COMMANDS or name in self.agent.ext.commands:
            self.last = ""
            self.gap("note")
            self.show(styled("1;34", "> " + text))
        if name in COMMANDS:
            return getattr(self, "cmd_" + name)(args)
        if name in self.agent.ext.commands:
            return self.start_command(name, args)
        prompts = load_prompts(self.cwd)
        if name in prompts:
            return self.send(expand_prompt(prompts[name], args), later, text)
        skill = name.removeprefix("skill:")
        if found := load_skills(self.cwd).get(skill):
            body = front_matter(found[1].read_text(errors="replace"))[1].strip()
            task = f"\n\nTask: {args}" if args else ""
            return self.send(f"Use the skill {skill} ({found[1]}):\n\n{body}{task}", later, text)
        if skill != name:
            return self.error(f"no skill {skill!r}")
        self.last = ""
        self.error(f"unknown command /{name}; try /help")

    def skill_command(self, name: str) -> str:
        """/name, or /skill:name where a command or prompt already has that name."""
        taken = name in COMMANDS or name in self.agent.ext.commands or name in load_prompts(self.cwd)
        return f"/skill:{name}" if taken else f"/{name}"

    def start_command(self, name: str, args: str) -> None:
        def job() -> None:
            out = self.agent.ext.commands[name][0](args)
            if isinstance(out, str) and out:
                self.show(out)
        self.start_side(job)

    def start_side(self, job: Callable[[], Any]) -> None:
        def body() -> None:
            try:
                job()
            except Exception as exc:
                self.error(f"{type(exc).__name__}: {exc}")
            self.redraw()
        threading.Thread(target=body, daemon=True).start()

    def exclusive(self, job: Callable[[], Any]) -> None:
        """Run something that must not overlap with the agent."""
        if not self.agent.begin():
            return self.error("busy; press Esc first")

        def body() -> None:
            try:
                job()
            except Aborted:
                self.notice("aborted")
            except (RigError, OSError) as exc:
                self.error(str(exc))
            finally:
                self._leftovers()
        self.start(body)

    def _leftovers(self) -> None:
        """Messages typed during an exclusive job still deserve an answer."""
        with self.agent.lock:
            more = self.agent._deliver(self.agent.steer, True) or self.agent._deliver(self.agent.later, False)
            if not more:
                self.agent.finish()
        if more:
            self.agent.run()

    # ---- commands

    def cmd_help(self, args: str) -> None:
        rows = [(f"/{k}", v) for k, v in COMMANDS.items()]
        rows += [(f"/{k}", v[1]) for k, v in sorted(self.agent.ext.commands.items())]
        rows += [(f"/{k}", "prompt") for k in sorted(load_prompts(self.cwd)) if k not in COMMANDS]
        rows += [(self.skill_command(k), v[0]) for k, v in sorted(load_skills(self.cwd).items())]
        wide = max(len(k) for k in [*dict(rows), *KEYS]) + 2
        self.show("\n".join(f"  {styled('36', k.ljust(wide))}{one_line(v, self.width - wide - 2)}" for k, v in rows)
                  + "\n\n" + "\n".join(f"  {styled('36', k.ljust(wide))}{v}" for k, v in KEYS.items()))

    def cmd_model(self, args: str) -> None:
        def job() -> None:
            if not args or not self.models:
                self.models = discover(self.cfg, self.url)[0]
            if not args:
                for n, m in enumerate(self.models, 1):
                    now = self.agent.model
                    mark = "*" if (m.id, m.server.label) == (now.id, now.server.label) else " "
                    size = kilo(m.ctx) if m.ctx_known else "?"
                    self.show(f"{mark}{n:>3}  {m.name}  ({m.server.kind} {m.server.label}, context {size}"
                              f"{', vision' if m.vision else ''}{'' if m.loaded else ', not loaded'})")
                if not self.models:
                    self.show("no chat models found")
                return
            if args.isdigit():
                if not 1 <= int(args) <= len(self.models):
                    raise RigError(f"no model {args}; /model lists them")
                model = self.models[int(args) - 1]
            else:
                model = pick_model(self.models, args)
            if not model.loaded:
                self.notice(f"loading {model.name}…")
            activate(model, self.cfg)
            self.agent.model = model
            self.agent.reset_count()
            self.notice(f"now using {model.name}, {model.ctx} tokens" + (f"; {model.note}" if model.note else ""))
        self.exclusive(job)

    def cmd_think(self, args: str) -> None:
        if args in THINK_LEVELS:
            self.agent.think = args
        elif args:
            return self.error("levels: " + ", ".join(THINK_LEVELS))
        self.notice(f"thinking level {self.agent.think}")

    def cmd_approve(self, args: str) -> None:
        if args in APPROVAL_MODES:
            self.agent.approval = args
        elif args:
            return self.error("modes: " + ", ".join(APPROVAL_MODES))
        self.notice(f"approval mode {self.agent.approval}")

    def use_session(self, session: Session) -> None:
        if not session.system:
            session.set_system(build_system(self.cwd))
        self.agent.session = session
        self.agent.reset_count()

    def cmd_new(self, args: str) -> None:
        def job() -> None:
            self.use_session(Session(self.cwd, self.cfg["save"]))
            self.notice("new session")
        self.exclusive(job)

    def cmd_clear(self, args: str) -> None:
        def job() -> None:
            self.use_session(Session(self.cwd, self.cfg["save"]))
            self.flush()
            self.show("\x1b[H\x1b[2J\x1b[3J" + styled("2", "new session"))  # screen, then scrollback
        self.exclusive(job)

    def cmd_resume(self, args: str) -> None:
        if not args.isdigit():
            return self.show(describe_sessions(self.cwd))

        def job() -> None:
            self.use_session(open_session(self.cwd, int(args)))
            self.replay()
        self.exclusive(job)

    def replay(self, count: int = 6) -> None:
        """Show the end of a reopened conversation."""
        self.notice(f"resumed: {self.agent.session.title()}")
        for _, msg in self.agent.session.context()[-count:]:
            text = content_text(msg["content"])
            if msg["role"] == "user":
                self.user(one_line(text, 300))
            elif msg["role"] == "assistant" and visible(text):
                md = Markdown()
                for line in strip_controls(visible(text)).split("\n"):
                    self.show_text(md.feed(line, self.width))
                self.show_text(md.end(self.width))
        self.count()

    def cmd_tree(self, args: str) -> None:
        if not args:
            return self.show(self.agent.session.tree())

        def job() -> None:
            entry = self._numbered(args)
            self.agent.session.move(self.agent.session.tip(entry["id"]))
            self.agent.reset_count()
            self.replay()
        self.exclusive(job)

    def _numbered(self, args: str) -> dict:
        users = self.agent.session.user_entries()
        if not args.isdigit() or not 1 <= int(args) <= len(users):
            raise RigError("give a message number from /tree")
        return users[int(args) - 1]

    def cmd_fork(self, args: str) -> None:
        def job() -> None:
            entry = self._numbered(args)
            self.agent.session.move(entry["parent"])
            self.agent.reset_count()
            text = content_text(entry["message"]["content"])

            def edit() -> None:
                if not self.app.current_buffer.text:
                    self.app.current_buffer.insert_text(text)
            self.loop.call_soon_threadsafe(edit)
            self.notice(f"branched from before message {args}; files are not reverted")
        self.exclusive(job)

    def cmd_compact(self, args: str) -> None:
        def job() -> None:
            if not self.agent.compact(force=True):
                self.notice("nothing to compact")
        self.exclusive(job)

    def cmd_session(self, args: str) -> None:
        s, m = self.agent.session, self.agent.model
        self.show(f"  file     {s.path or 'not saved'}\n  entries  {len(s.entries)}, {len(s.chain())} on this branch\n"
                  f"  context  {self.agent.used()} of {m.ctx}{'' if m.ctx_known else ' (assumed)'}\n"
                  f"  model    {m.name} on {m.server.kind} {m.server.label}{', vision' if m.vision else ''}")

    def cmd_reload(self, args: str) -> None:
        def job() -> None:
            cfg = load_config()
            self.cfg = self.agent.cfg = cfg
            self.agent.ext = Extensions(self.cwd, cfg, self.notice).load()
            self.agent.session.set_system(build_system(self.cwd))
            self.agent.reset_count()
            self.notice("reloaded")
        self.exclusive(job)

    def cmd_quit(self, args: str) -> None:
        self.quit = True

    cmd_exit = cmd_quit

    # ---- main loop

    def describe(self, command: str) -> str:
        """A few words on a /command, for the completion menu."""
        name = command[1:]
        if name in COMMANDS:
            return COMMANDS[name]
        if name in self.agent.ext.commands:
            return self.agent.ext.commands[name][1]
        return load_skills(self.cwd).get(name.removeprefix("skill:"), ("prompt",))[0]

    def complete_words(self, text: str) -> list[tuple[str, int, str]]:
        """(replacement, start offset, label) candidates for the text before the cursor."""
        if re.fullmatch(r"/\S*", text):
            names = [*COMMANDS, *self.agent.ext.commands, *load_prompts(self.cwd),
                     *(self.skill_command(s)[1:] for s in load_skills(self.cwd))]
            return [(f"/{n}", -len(text), f"/{n}") for n in dict.fromkeys(names) if n.startswith(text[1:])]
        match = re.search(r'(?:^|\s)@("?)([^"]*)$', text)
        if not match or (not match.group(1) and re.search(r"(?<!\\)\s", match.group(2))):
            return []
        typed = re.sub(r"\\(.)", r"\1", match.group(2))
        folder, stem = os.path.split(typed)
        try:
            entries = sorted(os.scandir(os.path.join(self.cwd, os.path.expanduser(folder))), key=lambda e: e.name)
        except OSError:
            return []
        out = []
        for e in entries:
            if e.name.lower().startswith(stem.lower()) and (stem.startswith(".") or not e.name.startswith(".")):
                slash = "/" if e.is_dir() else ""
                path = os.path.join(folder, e.name) + slash
                full = f'@"{path}' + ("" if slash else '"') if " " in path else "@" + path
                out.append((full, -len(match.group(1) + match.group(2)) - 1, e.name + slash))
        return out[:200]

    def bindings(self) -> Any:
        from prompt_toolkit.filters import has_completions
        from prompt_toolkit.key_binding import KeyBindings
        keys = KeyBindings()

        @keys.add("enter")
        def _(event):
            event.current_buffer.validate_and_handle()

        @keys.add("escape", "enter")
        def _(event):
            self.later = True
            event.current_buffer.validate_and_handle()

        @keys.add("c-j")
        def _(event):
            event.current_buffer.insert_text("\n")

        @keys.add("escape")
        def _(event):
            if event.current_buffer.complete_state:
                event.current_buffer.cancel_completion()
            else:
                self.abort_all()

        @keys.add("c-c")
        def _(event):
            if event.current_buffer.text:
                event.current_buffer.reset()
            elif self.agent.running or self.shells:
                self.abort_all()
            else:
                self.notice("Ctrl+D quits")

        @keys.add("c-d")
        def _(event):
            if event.current_buffer.text:
                event.current_buffer.delete()
            else:
                event.app.exit(exception=EOFError)

        @keys.add("c-g")
        def _(event):
            event.current_buffer.open_in_editor()

        @keys.add("tab")
        def _(event):
            buf = event.current_buffer
            found = self.complete_words(buf.document.text_before_cursor)
            if buf.complete_state and buf.complete_state.current_completion:
                buf.complete_next()
            elif len(found) == 1:  # at once: the menu shown while typing may still be on its way
                buf.cancel_completion()
                buf.delete_before_cursor(-found[0][1])
                buf.insert_text(found[0][0])
            elif buf.complete_state:
                buf.complete_next()
            else:
                buf.start_completion(insert_common_part=True)

        @keys.add("s-tab", filter=~has_completions)
        def _(event):
            self.agent.think = THINK_LEVELS[(THINK_LEVELS.index(self.agent.think) + 1) % len(THINK_LEVELS)]
            self.redraw()

        @keys.add("c-t")
        def _(event):
            self.show_thinking = not self.show_thinking
            self.redraw()
        return keys

    async def main(self, first: str) -> None:
        import asyncio

        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.filters import Condition
        from prompt_toolkit.history import FileHistory, InMemoryHistory
        from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
        from prompt_toolkit.keys import Keys
        from prompt_toolkit.patch_stdout import patch_stdout
        from prompt_toolkit.styles import Style

        ui = self

        class RigCompleter(Completer):
            def get_completions(self, document, event):
                for text, start, label in ui.complete_words(document.text_before_cursor):
                    about = one_line(ui.describe(text), 60) if text.startswith("/") else ""
                    yield Completion(text, start, display=label, display_meta=about)

        history: Any = InMemoryHistory()
        if self.cfg["save"]:
            DATA_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = DATA_DIR / "history"
            path.touch(mode=0o600)
            history = FileHistory(str(path))
        # Terminal focus reports (out, in). Unknown to prompt_toolkit, which would read them as Esc and abort.
        ANSI_SEQUENCES.update({"\x1b[O": Keys.Ignore, "\x1b[I": Keys.Ignore})
        prompt = PromptSession(
            message=self.prompt_message, bottom_toolbar=self.toolbar, key_bindings=self.bindings(), multiline=True,
            completer=RigCompleter(), refresh_interval=1, history=history, erase_when_done=True,
            prompt_continuation="  ",
            complete_while_typing=Condition(lambda: self.app.current_buffer.text.startswith("/")), enable_open_in_editor=False, tempfile_suffix=".md",
            style=Style.from_dict({"dim": "ansibrightblack", "ask": "ansiyellow bold", "arrow": "ansiblue bold",
                                   "busy": "ansibrightblack", "bottom-toolbar": "noreverse ansibrightblack",
                                   "completion-menu": "noinherit", "completion-menu.completion": "noinherit",
                                   "completion-menu.completion.current": "noinherit ansiblue bold",
                                   "completion-menu.meta.completion": "noinherit ansibrightblack",
                                   "completion-menu.meta.completion.current": "noinherit ansibrightblack"}))
        self.app = prompt.app
        self.loop = asyncio.get_running_loop()
        self.app.ttimeoutlen, self.app.timeoutlen = 0.05, 0.2
        with patch_stdout(raw=True):
            m = self.agent.model
            self.show(styled("1", "rig") + f"  {m.name} · {kilo(m.ctx)} context{' · vision' if m.vision else ''}"
                      + styled("2", "   /help for keys"))
            if m.note:
                self.notice(m.note)
            if self.agent.session.started:
                self.replay()
            pending = first
            while not self.quit:
                if pending:
                    text, pending = pending, ""
                else:
                    self.later = False
                    try:
                        text = await prompt.prompt_async()
                    except (EOFError, KeyboardInterrupt):
                        break
                try:
                    self.handle(text, self.later)
                except (RigError, OSError) as exc:
                    self.error(str(exc))
            for abort in list(self.shells):
                abort.set()
            if self.asking:
                self.asking["done"].set()
            self.agent.stop()
            if self.worker:
                self.worker.join(4)


# ---------------------------------------------------------------- command line

def piped_stdin() -> str:
    """Stdin only if it is a pipe or a file; anything else (a terminal, /dev/null, a socket) could block."""
    try:
        mode = os.fstat(0).st_mode
    except OSError:
        return ""
    return sys.stdin.buffer.read().decode("utf-8", "replace") if stat.S_ISFIFO(mode) or stat.S_ISREG(mode) else ""


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="rig", description="A small coding agent for local models.")
    p.add_argument("message", nargs="*", help="first message")
    p.add_argument("-p", "--print", action="store_true", help="answer once and exit; reads piped stdin")
    p.add_argument("--json", action="store_true", help="with -p, print events as JSON lines")
    p.add_argument("-q", "--quiet", action="store_true", help="with -p, print only the answer")
    p.add_argument("-c", "--continue", dest="cont", action="store_true", help="continue the latest session here")
    p.add_argument("-r", "--resume", nargs="?", type=int, const=0, metavar="N", help="list sessions, or open number N")
    p.add_argument("-m", "--model", help="pick a model by part of its name")
    p.add_argument("--url", help="use this server, e.g. http://host:8081/v1 (key in RIG_API_KEY)")
    p.add_argument("--think", choices=THINK_LEVELS)
    p.add_argument("--ask", action="store_true", help="ask before every command and file change")
    p.add_argument("--yolo", action="store_true", help="never ask")
    p.add_argument("--save", action="store_true", help="save this conversation, so that -c and -r can reopen it")
    p.add_argument("--no-session", action="store_true", help="save nothing, even with -c or \"save\" in config.json")
    args = p.parse_args(argv)
    if args.ask and args.yolo:
        p.error("--ask and --yolo exclude each other")
    if args.save and args.no_session:
        p.error("--save and --no-session exclude each other")
    if (args.json or args.quiet) and not args.print:
        p.error("--json and -q need -p")
    return args


def run_once(agent: Agent, ui: PlainUI, text: str) -> int:
    # Set explicitly: a script that starts rig with & hands it an ignored SIGINT.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    images, problems = attachments(text, agent.cwd, agent.model.vision)
    for problem in problems:
        ui.notice(problem)
    agent.submit(user_message(text, images))
    start = agent.session.head
    try:
        ok = agent.run()
    except KeyboardInterrupt:
        return 130
    chain = agent.session.chain()
    fresh = chain[next((n for n, e in enumerate(chain) if e["id"] == start), 0):]
    last = fresh[-1].get("message", {}) if fresh else {}
    answer = visible(content_text(last.get("content"))) if last.get("role") == "assistant" else ""
    ok = ok and bool(answer)
    if ui.as_json:
        ui.emit("result", ok=ok, text=answer, error=agent.last_error, context=agent.used(),
                session=str(agent.session.path or ""))
    elif answer:
        print(strip_controls(answer) if sys.stdout.isatty() else answer)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    cwd = os.getcwd()
    if args.resume == 0:
        print(describe_sessions(cwd))
        return 0
    cfg = load_config()
    if args.think:
        cfg["think"] = args.think
    if args.ask or args.yolo:
        cfg["approval"] = "ask" if args.ask else "yolo"
    if args.save or args.no_session:
        cfg["save"] = args.save
    text = " ".join(args.message)
    if args.print:
        text = "\n\n".join(t for t in (text, piped_stdin().strip()) if t)
        if not text:
            raise RigError("-p needs a message or piped input")
    elif not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise RigError("no terminal; use -p to answer once")

    if args.resume:
        session = open_session(cwd, args.resume)
    elif args.cont and list_sessions(cwd):
        session = open_session(cwd, 1)
    else:
        session = Session(cwd, cfg["save"])
    if args.no_session:
        session.path = None

    models, problems = discover(cfg, args.url)
    if not models:
        where = args.url or cfg["url"] or "ports " + ", ".join(map(str, cfg["ports"])) + " on this machine"
        raise RigError("\n".join([f"no chat model found at {where}. Start a model server, or give --url."] + problems))
    model = pick_model(models, args.model or cfg["model"])
    activate(model, cfg)
    if args.print:
        ui = PlainUI(args.quiet, args.json)
        agent = Agent(cfg, model, session, ui, cwd)
        if model.note:
            ui.notice(model.note)
        return run_once(agent, ui, text)
    import asyncio
    tui = TUI(cfg, cwd, models, args.url)
    tui.agent = Agent(cfg, model, session, tui, cwd)
    tui.count()
    asyncio.run(tui.main(text))
    if session_path := tui.agent.session.started and tui.agent.session.path:
        print(styled("2", f"session saved: {session_path}  (rig -c continues it)"))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RigError as exc:
        print(f"rig: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
