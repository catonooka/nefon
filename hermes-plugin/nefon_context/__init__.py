"""
`nefon_context` — Model-Aware ContextEngine Plugin for Local Qwen/Nefon Agents.

Subclasses Hermes's built-in `ContextCompressor` so 100% of native persistence, sidecar,
multimodal eviction, skill-safety, and fallback invariants stay intact, while adding four
targeted capabilities ONLY when the active model is a configured local MoE (`qwen4`/`qwen3`/`nefon`):

  1. Sweet-Spot Active Window Cap (`45,056` tokens instead of `200k+`), keeping Qwen4-35B-A3B
     inside its high-accuracy dense+PrefixRing zone while preserving `context_length >= 64K`.
  2. Lossless Reversible Observation Masking & Pre-Compaction Offload (`SessionOffloadStore`):
     folds stale heavy `tool` outputs (> `1,200` chars, older than the latest 6 tool results)
     into 1-line reversible stubs (`chk_XXXX`) and archives pre-compaction middle turns verbatim
     without polluting permanent `private:*` user memory.
  3. PrefixRing-Safe Tail Controller (`select_context()`):
     - Leaves `api_messages[:-tail]` untouched so `nefon-serve` 2,048-token BLAKE3-128 `PrefixRingCache`
       maintains maximum hit rate.
     - Collapses consecutive identical tool-call streaks (`>= 3`) or 2-step cycles (`>= 3` laps)
       out of the active turn tail to break Qwen induction-head lock-in.
     - Appends a compact `<nefon-tail-anchor>` onto ONLY the final message (inside `nefon`'s
       4,096-token dense VRAM Local-Tail Ring) with the pinned user goal, dead-ends, and archive hint.
  4. Engine Tool `nefon_session_recall`: deterministic lookup by `chunk_id` or hybrid/BM25 `query`.

When switched to a cloud model (Gemini, Claude, GPT), transparently acts as standard `ContextCompressor`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Optional

from agent.context_compressor import ContextCompressor, resolve_model_threshold
from agent.context_compressor_prune import tool_output_text
from hermes_constants import get_hermes_home

from .session_store import SessionOffloadStore

logger = logging.getLogger("agent.nefon_context")

_MEM_CTX_RE = re.compile(r"<memory-context>.*?</memory-context>", re.DOTALL)
_TAIL_ANCHOR_RE = re.compile(r"\n*<nefon-tail-anchor>.*?</nefon-tail-anchor>\s*\Z", re.DOTALL)
_FOLDED_MARKER = "[nefon_context folded "


def _load_engine_settings(hermes_home: str) -> dict[str, Any]:
    """Load engine tuning from ``<hermes_home>/nefon_context.json`` (a JSON object).

    Any key omitted from the file falls back to the built-in default below, so a
    minimal config can override just what matters for a given profile:

    - ``target_model_substrings``: model-name substrings (case-insensitive) that
      mark a model as a local target, e.g. ``["qwen4", "qwen3"]``.
    - ``target_base_urls``: base-URL substrings that also mark a model as a local
      target regardless of its name, e.g. ``["127.0.0.1:8082"]``.
    - ``active_window_tokens``: sweet-spot context cap applied to local targets.
    - ``proactive_prune_tokens``: prompt-token estimate above which stale tool
      outputs get folded even without a compaction pass.
    - ``protect_last_n_local``: how many trailing messages stay untouched for
      local targets (keeps the PrefixRing cache warm).
    - ``keep_recent_tool_results``: number of most-recent tool results kept
      verbatim before older ones are folded into reversible stubs.
    - ``fold_min_chars``: minimum tool-output length worth folding.
    - ``loop_collapse_threshold``: identical consecutive rounds (or 2-step cycle
      laps) before the circuit breaker collapses repeats.
    - ``recitation_after_tool_rounds``: tool rounds after which a tail anchor
      (goal + verified dead-ends) is recited onto the last message.
    - ``enable_remote_lsa``: mirror folded chunks into PHOTON-LSA persistent
      memory when available.
    - ``session_ttl_hours``: age after which session offload stores expire.
    """
    defaults: dict[str, Any] = {
        "target_model_substrings": ["qwen4", "qwen3", "nefon", "hyperfold"],
        "target_base_urls": ["127.0.0.1:8082", "localhost:8082"],
        "active_window_tokens": 131_072,
        "proactive_prune_tokens": 32_768,
        "protect_last_n_local": 8,
        "keep_recent_tool_results": 10,
        "fold_min_chars": 1_200,
        "loop_collapse_threshold": 3,
        "recitation_after_tool_rounds": 4,
        "enable_remote_lsa": True,
        "session_ttl_hours": 72.0,
    }
    cfg_path = Path(hermes_home) / "nefon_context.json"
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                defaults.update(loaded)
        except Exception as exc:
            logger.warning("nefon_context: invalid JSON in %s: %s", cfg_path, exc)
    return defaults


def _clean_goal_text(text: str, max_chars: int = 260) -> str:
    cleaned = _MEM_CTX_RE.sub("", text or "").strip()
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3] + "..."
    return cleaned


def _canonical_call_sig(tc: dict[str, Any]) -> tuple[str, str, str]:
    """Return `(tool_name, args_hash, human_preview)` for an OpenAI-format tool_call dict."""
    fn_raw = tc.get("function")
    fn: dict[str, Any] = fn_raw if isinstance(fn_raw, dict) else tc
    name = str(fn.get("name") or tc.get("name") or "unknown")
    raw_args = fn.get("arguments", tc.get("arguments", ""))
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            canon = json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            canon = raw_args.strip()
    else:
        try:
            canon = json.dumps(raw_args, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            canon = str(raw_args)
    h = hashlib.sha256(canon.encode("utf-8", errors="surrogatepass")).hexdigest()[:12]
    preview_compact = " ".join(canon.split())
    if len(preview_compact) > 90:
        preview_compact = preview_compact[:87] + "..."
    return name, h, f"{name}({preview_compact})"


def _parse_turn_tool_rounds(tail_msgs: list[dict[str, Any]]) -> list[tuple[int, int, str, str, bool]]:
    """Identify contiguous `(start_idx, end_idx_excl, round_sig_key, human_sig, had_error)` tool rounds in `tail_msgs`."""
    rounds: list[tuple[int, int, str, str, bool]] = []
    i = 0
    n = len(tail_msgs)
    while i < n:
        msg = tail_msgs[i]
        tcs = msg.get("tool_calls") if isinstance(msg, dict) and msg.get("role") == "assistant" else None
        if isinstance(tcs, list) and tcs:
            j = i + 1
            while j < n and isinstance(tail_msgs[j], dict) and tail_msgs[j].get("role") == "tool":
                j += 1
            if j > i + 1:
                sigs = [_canonical_call_sig(tc) for tc in tcs if isinstance(tc, dict)]
                round_key = "|".join(f"{nm}:{ah}" for nm, ah, _ in sigs)
                human_sig = ", ".join(hp for _, _, hp in sigs)[:140]
                had_err = False
                res_hashes: list[str] = []
                for k in range(i + 1, j):
                    c = str(tail_msgs[k].get("content") or "")
                    if '"exit_code": 0' not in c and (
                        '"error"' in c or "Traceback (most recent call last)" in c or '"status": "error"' in c
                    ):
                        had_err = True
                    # Strip volatile execute_code duration/execution_count before hashing result identity
                    c_norm = re.sub(r'"(duration_seconds|execution_count)"\s*:\s*[0-9.]+', "", c)
                    res_hashes.append(hashlib.sha256(c_norm.encode("utf-8", errors="surrogatepass")).hexdigest()[:10])
                full_sig = f"{round_key}=>{','.join(res_hashes)}"
                rounds.append((i, j, full_sig, human_sig, had_err))
                i = j
                continue
        i += 1
    return rounds


class NefonContextEngine(ContextCompressor):
    """Out-of-tree ContextEngine tuned for Qwen4-35B-A3B + nefon-serve PrefixRing + PHOTON-LSA."""

    def __init__(
        self,
        model: str = "qwen4-35b-a3b",
        threshold_percent: float = 0.50,
        protect_first_n: int = 3,
        protect_last_n: int = 8,
        summary_target_ratio: float = 0.15,
        quiet_mode: bool = False,
        base_url: str = "",
        api_key: str = "",
        config_context_length: Optional[int] = None,
        hermes_home: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self._nefon_lock = threading.RLock()
        self._hermes_home = str(hermes_home or get_hermes_home())
        self._settings = _load_engine_settings(self._hermes_home)
        self._cloud_protect_last_n = max(protect_last_n, 12)
        self._store: Optional[SessionOffloadStore] = None
        self._bound_session_id: str = ""
        self._local_target_active: bool = False

        super().__init__(
            model=model,
            threshold_percent=threshold_percent,
            protect_first_n=protect_first_n,
            protect_last_n=protect_last_n,
            summary_target_ratio=summary_target_ratio,
            quiet_mode=quiet_mode,
            base_url=base_url,
            api_key=api_key,
            config_context_length=config_context_length,
            proactive_prune_tokens=int(self._settings.get("proactive_prune_tokens", 20_480)),
            **kwargs,
        )
        self._refresh_target_mode()

    @property
    def name(self) -> str:
        return "nefon_context"

    def clone_for_agent(self) -> "NefonContextEngine":
        clone = NefonContextEngine(
            model=self.model,
            threshold_percent=getattr(self, "_config_threshold_percent", self.threshold_percent),
            protect_first_n=self.protect_first_n,
            protect_last_n=self.protect_last_n,
            summary_target_ratio=self.summary_target_ratio,
            quiet_mode=self.quiet_mode,
            base_url=self.base_url,
            api_key=getattr(self, "api_key", ""),
            config_context_length=self._config_context_length,
            hermes_home=self._hermes_home,
            provider=getattr(self, "provider", ""),
            api_mode=getattr(self, "api_mode", ""),
            model_thresholds=dict(getattr(self, "model_thresholds", {}) or {}),
        )
        return clone

    def _is_target_local_model(self, model: Optional[str] = None, base_url: Optional[str] = None) -> bool:
        m = str(model if model is not None else getattr(self, "model", "") or "").lower()
        u = str(base_url if base_url is not None else getattr(self, "base_url", "") or "").lower()
        for sub in self._settings.get("target_model_substrings", []):
            if sub and str(sub).lower() in m:
                return True
        for u_sub in self._settings.get("target_base_urls", []):
            if u_sub and str(u_sub).lower() in u:
                return True
        return False

    def _refresh_target_mode(self) -> None:
        self._local_target_active = self._is_target_local_model()
        if self._local_target_active:
            cap = int(self._settings.get("active_window_tokens", 131_072))
            if self.context_length > 0:
                # Honor explicit active_window_tokens directly (instead of clamping to 50% threshold_percent),
                # while keeping at least 32K tokens of headroom below context_length for <think> + completion.
                safe_ceiling = max(16_384, self.context_length - 32_768)
                self.threshold_tokens = min(cap, safe_ceiling)
            else:
                self.threshold_tokens = cap
            self.protect_last_n = int(self._settings.get("protect_last_n_local", 8))
            self._proactive_prune_tokens = int(self._settings.get("proactive_prune_tokens", 32_768))
            self._tail_token_budget = None
        else:
            self.protect_last_n = self._cloud_protect_last_n
            self._tail_token_budget = None

    def update_model(
        self,
        model: str,
        context_length: int,
        base_url: str = "",
        api_key: Any = "",
        provider: str = "",
        api_mode: str = "",
        max_tokens: int | None = None,
    ) -> None:
        super().update_model(
            model=model,
            context_length=context_length,
            base_url=base_url,
            api_key=api_key,
            provider=provider,
            api_mode=api_mode,
            max_tokens=max_tokens,
        )
        self._refresh_target_mode()

    def _ensure_store(self) -> SessionOffloadStore:
        with self._nefon_lock:
            sid = self._bound_session_id or getattr(self, "_session_id", "") or "ephemeral"
            if self._store is None or self._store.session_id != sid or self._store.hermes_home != self._hermes_home:
                self._store = SessionOffloadStore(
                    self._hermes_home,
                    sid,
                    enable_remote_lsa=bool(self._settings.get("enable_remote_lsa", True)),
                    ttl_hours=float(self._settings.get("session_ttl_hours", 72.0)),
                )
            return self._store

    def bind_session_state(self, session_db: Any = None, session_id: Optional[str] = None, **kwargs: Any) -> None:
        super_bind = getattr(super(), "bind_session_state", None)
        if callable(super_bind):
            super_bind(session_db=session_db, session_id=session_id, **kwargs)
        if session_id:
            with self._nefon_lock:
                self._bound_session_id = str(session_id)

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        home = kwargs.get("hermes_home")
        if home:
            self._hermes_home = str(home)
            self._settings = _load_engine_settings(self._hermes_home)
        if session_id:
            self._bound_session_id = str(session_id)
        if "model" in kwargs and kwargs["model"]:
            self.model = str(kwargs["model"])
        self._refresh_target_mode()
        store = self._ensure_store()
        store.prune_expired_sessions()

    def on_session_reset(self) -> None:
        super().on_session_reset()
        with self._nefon_lock:
            if self._store is not None:
                self._store.drop_session()
                self._store = None

    def on_session_end(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        with self._nefon_lock:
            if self._store is not None:
                self._store.prune_expired_sessions()

    # ── 1. Reversible Observation Masking (before LLM compaction) ────────────

    def _build_reversible_tool_stub(self, tool_name: str, args_preview: str, raw_content: str, chunk_id: str) -> str:
        body = tool_output_text(tool_name, raw_content)
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        head_hint = lines[0][:90] if lines else ""
        tail_hint = lines[-1][:90] if len(lines) > 1 else ""
        exit_m = re.search(r'"exit_code"\s*:\s*(-?\d+)', raw_content)
        exit_tag = f", exit={exit_m.group(1)}" if exit_m else ""
        preview_bits = f"first='{head_hint}'" + (f" | last='{tail_hint}'" if tail_hint and tail_hint != head_hint else "")
        return (
            f"{_FOLDED_MARKER}{chunk_id} | tool={tool_name} ({len(raw_content):,} chars{exit_tag}) "
            f"| args={args_preview[:80]} | {preview_bits} "
            f"| Full lossless output saved: call nefon_session_recall(chunk_id='{chunk_id}') or query"
        )

    def prune_tool_results_only(
        self,
        messages: list[dict[str, Any]],
        current_tokens: int | None = None,
        *,
        cold_cache: bool = False,
        turn_start: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        if not self._local_target_active:
            return super().prune_tool_results_only(
                messages, current_tokens, cold_cache=cold_cache, turn_start=turn_start
            )

        tok_est = current_tokens if current_tokens is not None else self.last_prompt_tokens
        prune_gate = int(self._settings.get("proactive_prune_tokens", 20_480))
        if not cold_cache and tok_est < prune_gate:
            return messages, 0

        # Boundary: never touch the active turn in progress (`turn_start` onwards)
        cutoff_idx = len(messages)
        if isinstance(turn_start, int) and 0 <= turn_start < len(messages):
            if isinstance(messages[turn_start], dict) and messages[turn_start].get("role") == "user":
                cutoff_idx = turn_start
            else:
                return messages, 0

        # Map tool_call_id -> (tool_name, args_preview) from assistant messages
        call_meta: dict[str, tuple[str, str]] = {}
        tool_positions: list[int] = []
        for idx in range(cutoff_idx):
            m = messages[idx]
            if not isinstance(m, dict):
                continue
            if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
                for tc in m["tool_calls"]:
                    if isinstance(tc, dict) and tc.get("id"):
                        nm, _, hp = _canonical_call_sig(tc)
                        call_meta[str(tc["id"])] = (nm, hp)
            elif m.get("role") == "tool":
                tool_positions.append(idx)

        keep_recent = int(self._settings.get("keep_recent_tool_results", 6))
        fold_min_chars = int(self._settings.get("fold_min_chars", 1_200))
        foldable_positions = set(tool_positions[:-keep_recent] if keep_recent > 0 else tool_positions)
        if not foldable_positions:
            return messages, 0

        store = self._ensure_store()
        out_msgs = list(messages)
        n_folded = 0
        for idx in sorted(foldable_positions):
            m = out_msgs[idx]
            content = m.get("content")
            if not isinstance(content, str) or len(content) < fold_min_chars or content.startswith(_FOLDED_MARKER):
                continue
            tc_id = str(m.get("tool_call_id") or "")
            t_name, t_preview = call_meta.get(tc_id, (str(m.get("name") or "tool"), ""))
            chunk_id = store.store_chunk(
                kind="tool_result",
                label=f"{t_name}: {t_preview}",
                text=content,
                metadata={"tool_name": t_name, "tool_call_id": tc_id},
            )
            stub = self._build_reversible_tool_stub(t_name, t_preview, content, chunk_id)
            replaced = dict(m)
            replaced["content"] = stub
            out_msgs[idx] = replaced
            n_folded += 1

        if n_folded > 0:
            logger.info("nefon_context: reversibly folded %d stale tool outputs into session store", n_folded)
            return out_msgs, n_folded

        return super().prune_tool_results_only(
            messages, current_tokens, cold_cache=cold_cache, turn_start=turn_start
        )

    # ── 2. Lossless Pre-Compaction Offload + Loop-Tail Scrub (`DeLoop` fix) ──

    def _scrub_loop_runs_in_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Collapse consecutive identical tool-call rounds (>=3) before compaction so `protect_last_n`
        never preserves a 10-step repetition loop across a compaction boundary (Google DeLoop fix)."""
        rounds = _parse_turn_tool_rounds(messages)
        if len(rounds) < 3:
            return messages
        drop_indices: set[int] = set()
        r_idx = 0
        while r_idx < len(rounds):
            end_run = r_idx + 1
            while end_run < len(rounds) and rounds[end_run][2] == rounds[r_idx][2]:
                end_run += 1
            run_len = end_run - r_idx
            if run_len >= 3:
                for mid in range(r_idx + 1, end_run - 1):
                    s_i, e_i = rounds[mid][0], rounds[mid][1]
                    drop_indices.update(range(s_i, e_i))
            r_idx = end_run
        if not drop_indices:
            return messages
        return [m for idx, m in enumerate(messages) if idx not in drop_indices]

    def compress(
        self,
        messages: list[dict[str, Any]],
        current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        force: bool = False,
        memory_context: str = "",
        bypass_cooldown: bool = False,
    ) -> list[dict[str, Any]]:
        if self._local_target_active and messages:
            store = self._ensure_store()
            # Archive middle slice verbatim before LLM summary elides details
            head_end = min(len(messages), 1 + self.protect_first_n)
            tail_start = max(head_end, len(messages) - self.protect_last_n)
            batch_lines: list[str] = []
            batch_chars = 0
            for m in messages[head_end:tail_start]:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or "")
                content = m.get("content")
                text = content if isinstance(content, str) else ""
                if text.startswith(_FOLDED_MARKER):
                    continue
                if role == "assistant" and isinstance(m.get("tool_calls"), list):
                    calls_txt = ", ".join(_canonical_call_sig(tc)[2] for tc in m["tool_calls"] if isinstance(tc, dict))
                    text = (text + "\nTool calls: " + calls_txt).strip()
                if len(text) < 120:
                    continue
                entry = f"[{role}] {text}"
                if batch_chars + len(entry) > 12_000 and batch_lines:
                    store.store_chunk(
                        kind="compacted_turns",
                        label=f"Compacted session slice ({len(batch_lines)} msgs)",
                        text="\n\n".join(batch_lines),
                    )
                    batch_lines = []
                    batch_chars = 0
                batch_lines.append(entry)
                batch_chars += len(entry)
            if batch_lines:
                store.store_chunk(
                    kind="compacted_turns",
                    label=f"Compacted session slice ({len(batch_lines)} msgs)",
                    text="\n\n".join(batch_lines),
                )
            messages = self._scrub_loop_runs_in_messages(messages)

        return super().compress(
            messages,
            current_tokens=current_tokens,
            focus_topic=focus_topic,
            force=force,
            memory_context=memory_context,
            bypass_cooldown=bypass_cooldown,
        )

    # ── 3. PrefixRing-Safe Tail Controller (`select_context`) ────────────────

    def select_context(
        self,
        request_messages: list[dict[str, Any]],
        *,
        conversation_messages: list[dict[str, Any]] | None = None,
        incoming_message: dict[str, Any] | None = None,
        budget_tokens: int = 0,
    ) -> list[dict[str, Any]] | None:
        if not self._local_target_active or not request_messages:
            return None

        # Locate the start of the active user turn so historical prefix `[:last_user_idx + 1]` is NEVER touched!
        last_user_idx = -1
        for idx in range(len(request_messages) - 1, -1, -1):
            m = request_messages[idx]
            if isinstance(m, dict) and m.get("role") == "user":
                last_user_idx = idx
                break
        if last_user_idx < 0:
            return None

        prefix = request_messages[: last_user_idx + 1]
        tail = list(request_messages[last_user_idx + 1 :])
        rounds = _parse_turn_tool_rounds(tail)

        collapse_at = int(self._settings.get("loop_collapse_threshold", 3))
        recite_at = int(self._settings.get("recitation_after_tool_rounds", 4))
        store = self._ensure_store()

        # A. Detect & collapse consecutive identical 1-step streaks OR 2-step (A->B) cycles in `tail`
        drop_tail_indices: set[int] = set()
        breaker_notes: dict[int, str] = {}  # tail_msg_idx -> circuit breaker note

        # 1-step consecutive identical rounds
        r = 0
        while r < len(rounds):
            end_r = r + 1
            while end_r < len(rounds) and rounds[end_r][2] == rounds[r][2]:
                end_r += 1
            streak = end_r - r
            if streak >= collapse_at:
                for mid in range(r + 1, end_r - 1):
                    drop_tail_indices.update(range(rounds[mid][0], rounds[mid][1]))
                last_round_end = rounds[end_r - 1][1] - 1
                breaker_notes[last_round_end] = (
                    f"[NEFON CIRCUIT BREAKER: Collapsed {streak - 1} byte-identical repeats of "
                    f"`{rounds[r][3]}`. DO NOT call this tool with the same arguments again — "
                    f"synthesize your answer from existing results now or switch to a different approach.]"
                )
            r = end_r

        # 2-step alternating cycle (A, B, A, B, A, B)
        if not breaker_notes and len(rounds) >= collapse_at * 2:
            tail_sigs = [rd[2] for rd in rounds]
            pair = tail_sigs[-2:]
            if pair[0] != pair[1]:
                laps = 1
                pos = len(tail_sigs) - 2
                while pos >= 2 and tail_sigs[pos - 2 : pos] == pair:
                    laps += 1
                    pos -= 2
                if laps >= collapse_at:
                    first_lap_end_round = pos + 2
                    last_lap_start_round = len(rounds) - 2
                    for mid in range(first_lap_end_round, last_lap_start_round):
                        drop_tail_indices.update(range(rounds[mid][0], rounds[mid][1]))
                    last_round_end = rounds[-1][1] - 1
                    cyc_desc = f"{rounds[-2][3]} -> {rounds[-1][3]}"
                    breaker_notes[last_round_end] = (
                        f"[NEFON CIRCUIT BREAKER: Collapsed {laps} identical 2-step cycles (`{cyc_desc}`). "
                        f"Break out of this cycle immediately — answer with what you have or try a new strategy.]"
                    )

        need_recitation = (len(rounds) >= recite_at) or (self.compression_count > 0 and len(rounds) >= 1)
        if not drop_tail_indices and not breaker_notes and not need_recitation:
            return None  # Stable no-op: zero overhead, 100% PrefixRing cache hit!

        # Rebuild `tail` with collapsed loop rounds removed and circuit-breaker note attached
        new_tail: list[dict[str, Any]] = []
        for t_idx, msg in enumerate(tail):
            if t_idx in drop_tail_indices:
                continue
            if t_idx in breaker_notes and isinstance(msg.get("content"), str):
                patched = dict(msg)
                patched["content"] = _TAIL_ANCHOR_RE.sub("", patched["content"]) + "\n\n" + breaker_notes[t_idx]
                new_tail.append(patched)
            else:
                new_tail.append(msg)

        selected = prefix + new_tail

        # B. 4K VRAM Local-Tail Ring Goal & Dead-End Recitation (appended ONLY to `selected[-1]`)
        if need_recitation and selected and isinstance(selected[-1].get("content"), str):
            user_raw = request_messages[last_user_idx].get("content")
            goal_str = _clean_goal_text(user_raw if isinstance(user_raw, str) else "")
            dead_ends: list[str] = []
            seen_de: set[str] = set()
            for _, _, _, h_sig, had_err in rounds:
                if had_err and h_sig not in seen_de:
                    seen_de.add(h_sig)
                    dead_ends.append(h_sig)
            for r_i in range(1, len(rounds)):
                if rounds[r_i][2] == rounds[r_i - 1][2] and rounds[r_i][3] not in seen_de:
                    seen_de.add(rounds[r_i][3])
                    dead_ends.append(f"repeated:{rounds[r_i][3]}")

            anchor_lines = ["<nefon-tail-anchor>"]
            if goal_str:
                anchor_lines.append(f"Active goal (step {len(rounds) + 1}): {goal_str}")
            if dead_ends:
                anchor_lines.append("Verified dead-ends (do NOT repeat): " + "; ".join(dead_ends[-4:]))
            if store.chunk_count > 0:
                recent_meta = store.list_recent_metadata(limit=3)
                ids_str = ", ".join(f"{c['chunk_id']}({c['chars']}c)" for c in recent_meta)
                anchor_lines.append(
                    f"Session archive: {store.chunk_count} lossless chunks available via `nefon_session_recall` (latest: {ids_str})."
                )
            anchor_lines.append("</nefon-tail-anchor>")

            last_copy = dict(selected[-1])
            base_content = _TAIL_ANCHOR_RE.sub("", last_copy["content"])
            last_copy["content"] = base_content + "\n\n" + "\n".join(anchor_lines)
            selected[-1] = last_copy

        return selected

    # ── 4. Engine Tool (`nefon_session_recall`) ──────────────────────────────

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        schema_params = {
            "type": "object",
            "properties": {
                "chunk_id": {
                    "type": "string",
                    "description": "Exact chunk ID from a `[nefon_context folded chk_XXXX ...]` stub (e.g. 'chk_0001').",
                },
                "query": {
                    "type": "string",
                    "description": "Search query (keywords, error message, filename, or Russian/English phrase) across all folded tool outputs and compacted turns in this session.",
                },
                "offset_chars": {
                    "type": "integer",
                    "description": "Character offset when paging through a large chunk via `chunk_id` (default 0).",
                    "default": 0,
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Max characters to return when reading `chunk_id` (default 6000, max 30000).",
                    "default": 6000,
                },
                "top_k": {
                    "type": "integer",
                    "description": "Max matching chunks to return for `query` search (default 5).",
                    "default": 5,
                },
            },
        }
        return [
            {
                "name": "nefon_session_recall",
                "description": (
                    "Recover exact, lossless raw tool outputs or earlier session turns that were folded "
                    "or compacted out of the active context window. Pass `chunk_id` (e.g. 'chk_0002') to "
                    "read exact lines, or `query` to search all archived chunks in the current session."
                ),
                "parameters": schema_params,
                "input_schema": schema_params,
            }
        ]

    def handle_tool_call(self, name: str, args: dict[str, Any], **kwargs: Any) -> str:
        if name != "nefon_session_recall":
            return json.dumps({"error": f"Unknown context engine tool: {name}"})
        store = self._ensure_store()
        chunk_id = str(args.get("chunk_id") or "").strip()
        query = str(args.get("query") or "").strip()
        if chunk_id:
            rec = store.get_chunk(
                chunk_id,
                offset_chars=int(args.get("offset_chars") or 0),
                max_chars=int(args.get("max_chars") or 6000),
            )
            if rec is None:
                return json.dumps(
                    {"error": f"Chunk '{chunk_id}' not found in current session store ({store.chunk_count} chunks available)."},
                    ensure_ascii=False,
                )
            return json.dumps(rec, ensure_ascii=False)
        if query:
            hits = store.search(query, top_k=max(1, min(20, int(args.get("top_k") or 5))))
            return json.dumps(
                {"query": query, "total_session_chunks": store.chunk_count, "results": hits},
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "total_session_chunks": store.chunk_count,
                "recent_chunks": store.list_recent_metadata(limit=10),
                "hint": "Provide `chunk_id` (e.g. 'chk_0001') or `query` to retrieve archived session content.",
            },
            ensure_ascii=False,
        )


def register(ctx: Any) -> None:
    ctx.register_context_engine(NefonContextEngine())
