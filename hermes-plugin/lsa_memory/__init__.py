"""
Hermes MemoryProvider plugin for Isolated 3-Tier PHOTON-LSA Memory (`nefon-serve`).

Works identically whether the active chat model is local (`qwen4-35b-a3b`) OR cloud
(`google/gemini-4-neon`, Claude, GPT): `nefon-serve` acts as the isolated neural memory
coprocessor over HTTP (`/v1/memory/*`) using per-profile Bearer tokens.

Multiplexing-safe (#140058):
  - Zero module/class-level mutable profile state.
  - Every `register(ctx)` constructs a fresh `LsaMemoryProvider` instance.
  - `initialize(session_id, **kwargs)` binds URL, Bearer token, and settings strictly from
    the profile's `hermes_home` (`<hermes_home>/lsa_memory.json` or `<hermes_home>/.env`).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from agent.memory_provider import MemoryProvider

try:
    from agent.memory_provider import RecallStatus  # type: ignore[attr-defined]
except Exception:  # pragma: no cover - optional on older Hermes builds
    RecallStatus = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


def _parse_dotenv_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                out[k] = v
    except Exception as e:
        logger.debug("lsa_memory: failed reading %s: %s", path, e)
    return out


def _load_profile_config(hermes_home: str) -> dict[str, Any]:
    """Read profile-scoped config from `<hermes_home>/lsa_memory.json` and `<hermes_home>/.env`."""
    home = Path(hermes_home)
    cfg: dict[str, Any] = {
        "url": "http://127.0.0.1:8082",
        "token": "",
        "mode": "hybrid",
        "top_k": 5,
        "top_buckets": 96,
        "auto_recall": True,
        "auto_retain": True,
        "use_photon": True,
        "timeout_s": 5.0,
        "min_turn_chars": 24,
    }

    # 1. Profile JSON config (preferred)
    json_path = home / "lsa_memory.json"
    if json_path.is_file():
        try:
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception as e:
            logger.warning("lsa_memory: invalid JSON in %s: %s", json_path, e)

    # 2. Profile .env overrides (LSA_MEMORY_URL, LSA_MEMORY_TOKEN, LSA_MEMORY_MODE)
    dotenv = _parse_dotenv_file(home / ".env")
    for env_key, cfg_key in (
        ("LSA_MEMORY_URL", "url"),
        ("LSA_MEMORY_TOKEN", "token"),
        ("LSA_MEMORY_MODE", "mode"),
    ):
        val = dotenv.get(env_key) or os.environ.get(env_key)
        if val and not cfg.get(cfg_key):
            cfg[cfg_key] = val
        elif env_key == "LSA_MEMORY_URL" and dotenv.get(env_key):
            cfg["url"] = dotenv[env_key]
        elif env_key == "LSA_MEMORY_TOKEN" and dotenv.get(env_key):
            cfg["token"] = dotenv[env_key]

    cfg["url"] = str(cfg["url"]).rstrip("/")
    cfg["top_k"] = max(1, min(50, int(cfg.get("top_k", 5))))
    cfg["top_buckets"] = max(8, min(512, int(cfg.get("top_buckets", 96))))
    cfg["timeout_s"] = max(0.5, float(cfg.get("timeout_s", 5.0)))
    return cfg


_MEM_CTX_RE = re.compile(r"<memory-context>.*?</memory-context>", re.DOTALL)
_NOISE_PREFIXES = (
    "[INTERNAL NOTIFICATION",
    "[IMPORTANT: Background process",
    "[IMPORTANT: You are running as a scheduled cron job",
    "[CONTEXT COMPACTION",
    "Review the conversation above and update the skill library",
    "Cronjob Response:",
)
_TRIVIAL_PINGS = frozenset({
    "hi", "hello", "hey", "ok", "okay", "yes", "no", "thanks", "thx", "ping", "test",
    "привет", "ок", "окей", "да", "нет", "спасибо", "ага", "угу", "тут?", "ты тут?",
    "ты тут", "на связи?", "прием", "тест",
})


def _clean_user_turn(text: str) -> str:
    cleaned = _MEM_CTX_RE.sub("", text or "").strip()
    return cleaned


def _is_noisy_turn(user_clean: str, assistant_clean: str, min_chars: int) -> bool:
    if not user_clean and not assistant_clean:
        return True
    for pfx in _NOISE_PREFIXES:
        if pfx in user_clean:
            return True
    u_norm = re.sub(r"[.!?,…\s]+", " ", user_clean.lower()).strip()
    if u_norm in _TRIVIAL_PINGS and len(assistant_clean) < 400:
        return True
    if len(user_clean) + len(assistant_clean) < min_chars:
        return True
    return False


class LsaMemoryProvider(MemoryProvider):
    """Per-profile isolated PHOTON-LSA memory provider backed by `nefon-serve`."""

    def __init__(self) -> None:
        self._initialized = False
        self._hermes_home = ""
        self._session_id = ""
        self._agent_context = "primary"
        self._agent_identity = ""
        self._cfg: dict[str, Any] = {}
        self._last_recall_count = 0
        self._bg_threads: list[threading.Thread] = []
        self._bg_lock = threading.Lock()

    @property
    def name(self) -> str:
        return "lsa_memory"

    def is_available(self) -> bool:
        """Fast local config check (no network calls per MemoryProvider contract)."""
        # Available whenever configured via env or any profile lsa_memory.json
        home = os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes"))
        cfg = _load_profile_config(home)
        return bool(cfg.get("url"))

    def unavailable_reason(self) -> str:
        return "Configure <hermes_home>/lsa_memory.json (url + token) and run nefon-serve with --memory-dir"

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        if self._initialized:
            return
        self._session_id = session_id or ""
        self._hermes_home = str(kwargs.get("hermes_home") or os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes"))
        self._agent_context = str(kwargs.get("agent_context") or "primary")
        self._agent_identity = str(kwargs.get("agent_identity") or "")
        self._cfg = _load_profile_config(self._hermes_home)
        self._initialized = True
        logger.info(
            "lsa_memory initialized (home=%s, url=%s, mode=%s, auth=%s, ctx=%s)",
            self._hermes_home,
            self._cfg["url"],
            self._cfg["mode"],
            bool(self._cfg.get("token")),
            self._agent_context,
        )

    def _http_json(
        self,
        method: str,
        path: str,
        payload: Optional[dict[str, Any]] = None,
        timeout_s: Optional[float] = None,
    ) -> tuple[int, dict[str, Any]]:
        url = f"{self._cfg['url']}{path}"
        headers = {"Content-Type": "application/json"}
        tok = self._cfg.get("token")
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        t_out = timeout_s if timeout_s is not None else float(self._cfg.get("timeout_s", 5.0))
        try:
            with urllib.request.urlopen(req, timeout=t_out) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, {"error": {"message": raw or str(e)}}
        except Exception as e:
            return 0, {"error": {"message": str(e)}}

    def system_prompt_block(self) -> str:
        return (
            "PHOTON-LSA 3-tier persistent memory is active (strictly scoped to your user profile and shared scopes).\n"
            "Use lsa_memory_recall to search past episodes, lsa_memory_store to save durable facts/notes, "
            "and lsa_memory_forget to remove outdated or wrong episodes."
        )

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        self._last_recall_count = 0
        if not self._initialized or not self._cfg.get("auto_recall", True) or not query or len(query.strip()) < 3:
            return ""
        status, data = self._http_json(
            "POST",
            "/v1/memory/recall",
            {
                "query": query.strip(),
                "top_k": self._cfg["top_k"],
                "top_buckets": self._cfg["top_buckets"],
                "mode": self._cfg["mode"],
                "include_text": False,
            },
            timeout_s=min(4.0, float(self._cfg.get("timeout_s", 5.0))),
        )
        if status != 200:
            logger.debug("lsa_memory prefetch skipped (status=%s): %s", status, data)
            return ""
        hits = data.get("results") or []
        if not hits:
            return ""

        lines = ["[Recalled Memory (PHOTON-LSA)]"]
        for h in hits:
            scope = h.get("scope", "")
            ts = h.get("timestamp", "")
            ep_id = h.get("episode_id", "")
            snippet = (h.get("snippet") or "").strip().replace("\n", " ")
            if len(snippet) > 420:
                snippet = snippet[:417] + "..."
            tag = f"{scope} | {ts}" if ts else scope
            lines.append(f"- ({tag}, id={ep_id}) {snippet}")
        self._last_recall_count = len(hits)
        return "\n".join(lines)

    def recall_status(self) -> Any:
        if RecallStatus is None or self._last_recall_count <= 0:
            return None
        try:
            return RecallStatus(count=self._last_recall_count, provider=self.name)
        except Exception:
            return None

    def _spawn_ingest(self, payload: dict[str, Any]) -> None:
        def _worker() -> None:
            st, resp = self._http_json("POST", "/v1/memory/ingest", payload, timeout_s=30.0)
            if st != 200:
                logger.warning("lsa_memory async ingest failed (status=%s): %s", st, resp)

        th = threading.Thread(target=_worker, daemon=True)
        with self._bg_lock:
            self._bg_threads = [t for t in self._bg_threads if t.is_alive()]
            self._bg_threads.append(th)
        th.start()

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        turn_author: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self._initialized or not self._cfg.get("auto_retain", True):
            return
        if self._agent_context != "primary":
            return
        u_txt = _clean_user_turn(user_content or "")
        a_txt = (assistant_content or "").strip()
        if _is_noisy_turn(u_txt, a_txt, int(self._cfg.get("min_turn_chars", 24))):
            return

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        author_name = (turn_author or {}).get("name") or ""
        role_u = f"user ({author_name})" if author_name else "user"
        text = f"{role_u}: {u_txt}\nassistant: {a_txt}"
        meta: dict[str, Any] = {"session_id": session_id or self._session_id, "source": "sync_turn"}
        if turn_author:
            meta["turn_author"] = turn_author

        self._spawn_ingest({
            "timestamp": now_iso,
            "text": text,
            "use_photon": bool(self._cfg.get("use_photon", True)),
            "metadata": meta,
        })

    def on_pre_compress(self, messages: list[dict[str, Any]]) -> str:
        if not self._initialized or self._agent_context != "primary" or not messages:
            return ""
        parts: list[str] = []
        for m in messages:
            role = m.get("role", "")
            if role not in ("user", "assistant"):
                continue
            content = m.get("content", "")
            if isinstance(content, list):
                content = " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
            if isinstance(content, str) and content.strip():
                parts.append(f"{role}: {content.strip()}")
        if not parts:
            return ""
        blob = "\n".join(parts)
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        st, resp = self._http_json(
            "POST",
            "/v1/memory/ingest",
            {
                "timestamp": now_iso,
                "text": blob,
                "use_photon": bool(self._cfg.get("use_photon", True)),
                "metadata": {"session_id": self._session_id, "source": "pre_compress"},
            },
            timeout_s=45.0,
        )
        if st == 200:
            return f"Archived {resp.get('n_tokens', 0)} tokens to PHOTON-LSA memory ({resp.get('episode_id')})."
        return ""

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs: Any,
    ) -> None:
        self._session_id = new_session_id or ""
        self._last_recall_count = 0

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        schemas = [
            {
                "name": "lsa_memory_recall",
                "description": "Search isolated 3-tier PHOTON-LSA persistent memory across your allowed scopes (private + shared).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Natural-language search query"},
                        "top_k": {"type": "integer", "description": "Maximum episodes to return (default 5)", "default": 5},
                        "mode": {"type": "string", "enum": ["hybrid", "lsa", "bm25"], "default": "hybrid"},
                        "scopes": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional subset of allowed read_scopes to search",
                        },
                        "include_text": {"type": "boolean", "description": "Include full episode text in addition to snippet", "default": False},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "lsa_memory_store",
                "description": "Store a durable note, fact, or episode into your profile's isolated PHOTON-LSA write_scope.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Fact, decision, or episode text to store"},
                        "timestamp": {"type": "string", "description": "Optional ISO date/time label (defaults to now)"},
                        "episode_id": {"type": "string", "description": "Optional custom episode ID"},
                        "metadata": {"type": "object", "description": "Optional structured metadata tags"},
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "lsa_memory_forget",
                "description": "Soft-delete (tombstone) an episode by ID inside your writable scope.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "episode_id": {"type": "string", "description": "Episode ID to forget"},
                    },
                    "required": ["episode_id"],
                },
            },
            {
                "name": "lsa_memory_stats",
                "description": "Inspect PHOTON-LSA memory statistics (episodes, tokens, Ward buckets) for your allowed scopes.",
                "parameters": {"type": "object", "properties": {}},
            },
        ]
        # Provide input_schema mirror for plugin loaders expecting Anthropic-style key
        for s in schemas:
            s["input_schema"] = s["parameters"]
        return schemas

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        if not self._initialized:
            return json.dumps({"error": "lsa_memory provider not initialized"})

        if tool_name == "lsa_memory_recall":
            query = str(args.get("query", "")).strip()
            if not query:
                return json.dumps({"error": "query is required"})
            payload: dict[str, Any] = {
                "query": query,
                "top_k": int(args.get("top_k", self._cfg.get("top_k", 5))),
                "top_buckets": int(self._cfg.get("top_buckets", 96)),
                "mode": str(args.get("mode", self._cfg.get("mode", "hybrid"))),
                "include_text": bool(args.get("include_text", False)),
            }
            if args.get("scopes"):
                payload["scopes"] = list(args["scopes"])
            st, resp = self._http_json("POST", "/v1/memory/recall", payload, timeout_s=15.0)
            return json.dumps({"status": st, **resp}, ensure_ascii=False)

        if tool_name == "lsa_memory_store":
            text = str(args.get("text", "")).strip()
            if not text:
                return json.dumps({"error": "text is required"})
            ts = str(args.get("timestamp", "")).strip() or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            payload = {
                "text": text,
                "timestamp": ts,
                "use_photon": bool(self._cfg.get("use_photon", True)),
                "metadata": args.get("metadata") if isinstance(args.get("metadata"), dict) else {"source": "tool"},
            }
            if args.get("episode_id"):
                payload["episode_id"] = str(args["episode_id"])
            st, resp = self._http_json("POST", "/v1/memory/ingest", payload, timeout_s=30.0)
            return json.dumps({"status": st, **resp}, ensure_ascii=False)

        if tool_name == "lsa_memory_forget":
            ep_id = str(args.get("episode_id", "")).strip()
            if not ep_id:
                return json.dumps({"error": "episode_id is required"})
            st, resp = self._http_json("POST", f"/v1/memory/forget/{ep_id}", {}, timeout_s=10.0)
            return json.dumps({"status": st, **resp}, ensure_ascii=False)

        if tool_name == "lsa_memory_stats":
            st, resp = self._http_json("GET", "/v1/memory/stats", None, timeout_s=10.0)
            return json.dumps({"status": st, **resp}, ensure_ascii=False)

        return json.dumps({"error": f"unknown tool: {tool_name}"})

    def shutdown(self) -> None:
        with self._bg_lock:
            threads = list(self._bg_threads)
            self._bg_threads.clear()
        for t in threads:
            t.join(timeout=2.0)
        self._initialized = False


def register(ctx: Any) -> None:
    """Register a fresh LsaMemoryProvider instance per agent/profile."""
    provider = LsaMemoryProvider()
    ctx.register_memory_provider(provider)
    logger.info("lsa_memory provider registered with %d tools.", len(provider.get_tool_schemas()))
