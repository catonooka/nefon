"""
Isolated Reversible Session Offload Store for `nefon_context`.

Dual-mode operation (parameterized, zero hardcoded profile/principal names):
  1. Local crash-safe JSONL + UTF-8 BM25 archive under `<hermes_home>/cache/nefon_context/<session_slug>/`
     (always active; guarantees zero loss and zero writes to permanent `private:*` memory).
  2. Optional live `nefon-serve` (`v0.4.2+`) neural NoPE-64d LSA + BM25 ephemeral scope
     `session:<principal_id>:<session_slug>` (discovered dynamically via `/v1/memory/stats`,
     dropped cleanly via `/v1/memory/drop_scope` on reset/expiry; auto-disabled with zero
     retries if the running server is `v0.4.1` and returns 403 on `session:*`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

try:
    from agent.redact import redact_sensitive_text
except Exception:  # pragma: no cover - standalone unit test fallback
    def redact_sensitive_text(text: str, **_kwargs: Any) -> str:
        return text

logger = logging.getLogger("agent.nefon_context")

_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁёІіЇїЄєҐґ_./:-]{2,}", re.UNICODE)
_SLUG_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def sanitize_session_slug(session_id: str) -> str:
    slug = _SLUG_SAFE_RE.sub("_", (session_id or "default").strip()).strip("._-")
    if not slug:
        slug = "default"
    return slug[:96]


def tokenize_bm25(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        tokens.append(raw)
        # Also split snake_case / path segments so code/file queries match substrings cleanly
        if any(sep in raw for sep in ("_", "/", ".", ":", "-")):
            for part in re.split(r"[_/.:-]+", raw):
                if len(part) >= 2 and part != raw:
                    tokens.append(part)
    return tokens


def _parse_dotenv(path: Path) -> dict[str, str]:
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
    except Exception:
        pass
    return out


def load_lsa_credentials(hermes_home: str) -> tuple[str, str]:
    """Load `(base_url, bearer_token)` from `<hermes_home>/lsa_memory.json` or `.env`."""
    home = Path(hermes_home)
    url = "http://127.0.0.1:8082"
    token = ""
    json_path = home / "lsa_memory.json"
    if json_path.is_file():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                url = str(data.get("url") or url)
                token = str(data.get("token") or token)
        except Exception:
            pass
    dotenv = _parse_dotenv(home / ".env")
    url = str(dotenv.get("LSA_MEMORY_URL") or os.environ.get("LSA_MEMORY_URL") or url).rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    token = str(dotenv.get("LSA_MEMORY_TOKEN") or os.environ.get("LSA_MEMORY_TOKEN") or token)
    return url, token


class SessionOffloadStore:
    """Thread-safe reversible intra-session chunk store with UTF-8 BM25 + optional neural LSA RRF."""

    def __init__(
        self,
        hermes_home: str,
        session_id: str,
        *,
        enable_remote_lsa: bool = True,
        ttl_hours: float = 72.0,
    ) -> None:
        self._lock = threading.RLock()
        self.hermes_home = str(hermes_home or os.path.expanduser("~/.hermes"))
        self.session_id = str(session_id or "default")
        self.session_slug = sanitize_session_slug(self.session_id)
        self.cache_root = Path(self.hermes_home) / "cache" / "nefon_context"
        self.session_dir = self.cache_root / self.session_slug
        self.chunks_file = self.session_dir / "chunks.jsonl"
        self.ttl_hours = float(ttl_hours)

        self.lsa_url, self.lsa_token = load_lsa_credentials(self.hermes_home)
        self.enable_remote_lsa = bool(enable_remote_lsa and self.lsa_url)
        self._principal_id: Optional[str] = None
        self._remote_ephemeral_supported: Optional[bool] = None

        self._chunks: list[dict[str, Any]] = []
        self._by_id: dict[str, int] = {}
        self._by_sha256: dict[str, str] = {}
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._doc_lens: list[int] = []
        self._total_doc_len: int = 0

        self._load_existing_locked()

    @property
    def chunk_count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def list_recent_metadata(self, limit: int = 6) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for rec in self._chunks[-limit:]:
                out.append({
                    "chunk_id": rec["chunk_id"],
                    "kind": rec["kind"],
                    "label": rec["label"],
                    "chars": rec["chars"],
                })
            return out

    def _load_existing_locked(self) -> None:
        if not self.chunks_file.is_file():
            return
        try:
            for line in self.chunks_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict) or "chunk_id" not in rec or "text" not in rec:
                    continue
                if rec["chunk_id"] in self._by_id:
                    continue
                self._index_record_locked(rec)
        except Exception as exc:
            logger.debug("nefon_context: failed loading existing chunks from %s: %s", self.chunks_file, exc)

    def _index_record_locked(self, rec: dict[str, Any]) -> None:
        idx = len(self._chunks)
        self._chunks.append(rec)
        self._by_id[rec["chunk_id"]] = idx
        if rec.get("sha256"):
            self._by_sha256[rec["sha256"]] = rec["chunk_id"]
        searchable = f"{rec.get('label', '')}\n{rec.get('text', '')}"
        toks = tokenize_bm25(searchable)
        dl = len(toks)
        self._doc_lens.append(dl)
        self._total_doc_len += dl
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        for term, cnt in tf.items():
            self._postings.setdefault(term, []).append((idx, cnt))

    def _http_json(
        self, method: str, path: str, payload: Optional[dict[str, Any]] = None, timeout_s: float = 2.5,
    ) -> tuple[int, dict[str, Any]]:
        headers = {"Content-Type": "application/json"}
        if self.lsa_token:
            headers["Authorization"] = f"Bearer {self.lsa_token}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(f"{self.lsa_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as he:
            raw = ""
            try:
                raw = he.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            try:
                parsed = json.loads(raw) if raw else {"error": str(he)}
            except Exception:
                parsed = {"error": raw or str(he)}
            return he.code, parsed
        except Exception as exc:
            return 0, {"error": str(exc)}

    def _resolve_ephemeral_scope_locked(self) -> Optional[str]:
        if not self.enable_remote_lsa or self._remote_ephemeral_supported is False:
            return None
        if self._principal_id is None:
            status, data = self._http_json("GET", "/v1/memory/stats", timeout_s=1.5)
            if status == 200 and isinstance(data.get("principal"), str) and data["principal"]:
                self._principal_id = data["principal"]
            else:
                self._remote_ephemeral_supported = False
                return None
        return f"session:{self._principal_id}:{self.session_slug}"

    def store_chunk(
        self,
        *,
        kind: str,
        label: str,
        text: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Persist `text` losslessly (redacted) and return its deterministic `chunk_id` (`chk_XXXX`)."""
        clean_text = redact_sensitive_text(text or "", force=True, redact_url_credentials=True)
        digest = hashlib.sha256(clean_text.encode("utf-8", errors="surrogatepass")).hexdigest()

        with self._lock:
            existing = self._by_sha256.get(digest)
            if existing:
                return existing

            chunk_id = f"chk_{len(self._chunks) + 1:04d}"
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rec: dict[str, Any] = {
                "chunk_id": chunk_id,
                "session_id": self.session_id,
                "timestamp": ts,
                "kind": kind,
                "label": (label or kind)[:240],
                "chars": len(clean_text),
                "sha256": digest,
                "metadata": metadata or {},
                "text": clean_text,
            }
            self.session_dir.mkdir(parents=True, exist_ok=True)
            with open(self.chunks_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            try:
                os.chmod(self.chunks_file, 0o600)
            except OSError:
                pass
            self._index_record_locked(rec)

            # Best-effort push to ephemeral scope `session:<principal>:<slug>` on nefon v0.4.2+
            ephemeral_scope = self._resolve_ephemeral_scope_locked()
            if ephemeral_scope:
                status, _ = self._http_json(
                    "POST",
                    "/v1/memory/ingest",
                    {
                        "scope": ephemeral_scope,
                        "episode_id": chunk_id,
                        "timestamp": ts,
                        "text": f"[{chunk_id} | {rec['label']}]\n{clean_text[:24000]}",
                        "metadata": {"chunk_id": chunk_id, "kind": kind},
                    },
                    timeout_s=2.5,
                )
                if status == 200:
                    self._remote_ephemeral_supported = True
                elif status in (401, 403, 404, 503, 0):
                    # Running v0.4.1 without session:* ACL -> keep 100% local JSONL+BM25, never touch private:*
                    self._remote_ephemeral_supported = False

            return chunk_id

    def get_chunk(self, chunk_id: str, *, offset_chars: int = 0, max_chars: int = 6000) -> Optional[dict[str, Any]]:
        with self._lock:
            idx = self._by_id.get((chunk_id or "").strip())
            if idx is None:
                return None
            rec = self._chunks[idx]
            full = rec["text"]
            start = max(0, int(offset_chars or 0))
            limit = max(256, min(30000, int(max_chars or 6000)))
            end = min(len(full), start + limit)
            return {
                "chunk_id": rec["chunk_id"],
                "kind": rec["kind"],
                "label": rec["label"],
                "timestamp": rec["timestamp"],
                "total_chars": len(full),
                "offset_chars": start,
                "returned_chars": end - start,
                "has_more": end < len(full),
                "next_offset_chars": end if end < len(full) else None,
                "content": full[start:end],
            }

    def search(self, query: str, *, top_k: int = 5, snippet_chars: int = 900) -> list[dict[str, Any]]:
        q_toks = tokenize_bm25(query or "")
        with self._lock:
            n_docs = len(self._chunks)
            if n_docs == 0:
                return []

            bm25_scores: dict[int, float] = {}
            if q_toks:
                avgdl = max(1.0, self._total_doc_len / float(n_docs))
                k1, b = 1.5, 0.75
                seen_terms = set(q_toks)
                for term in seen_terms:
                    plist = self._postings.get(term)
                    if not plist:
                        continue
                    df = len(plist)
                    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                    for doc_idx, tf in plist:
                        dl = self._doc_lens[doc_idx]
                        denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                        bm25_scores[doc_idx] = bm25_scores.get(doc_idx, 0.0) + idf * (tf * (k1 + 1.0)) / denom

            # Optional RRF fusion with remote neural LSA ephemeral scope when active (`v0.4.2+`)
            rrf_scores: dict[int, float] = {}
            bm25_ranked = sorted(bm25_scores.items(), key=lambda kv: kv[1], reverse=True)
            for rank, (doc_idx, _) in enumerate(bm25_ranked):
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (60.0 + rank + 1.0)

            if self._remote_ephemeral_supported and self._principal_id and query.strip():
                ephemeral_scope = f"session:{self._principal_id}:{self.session_slug}"
                status, data = self._http_json(
                    "POST",
                    "/v1/memory/recall",
                    {"query": query, "scopes": [ephemeral_scope], "top_k": max(top_k * 2, 6), "mode": "hybrid"},
                    timeout_s=2.0,
                )
                if status == 200 and isinstance(data.get("results"), list):
                    for rank, hit in enumerate(data["results"]):
                        cid = str(hit.get("episode_id") or "")
                        d_idx = self._by_id.get(cid)
                        if d_idx is not None:
                            rrf_scores[d_idx] = rrf_scores.get(d_idx, 0.0) + 1.2 / (60.0 + rank + 1.0)

            if not rrf_scores:
                # Fallback to most recent chunks when query terms didn't hit exact tokens
                cand_indices = list(range(max(0, n_docs - top_k), n_docs))[::-1]
            else:
                cand_indices = [idx for idx, _ in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]]

            results: list[dict[str, Any]] = []
            for doc_idx in cand_indices:
                rec = self._chunks[doc_idx]
                snippet = self._best_window(rec["text"], q_toks, snippet_chars)
                results.append({
                    "chunk_id": rec["chunk_id"],
                    "kind": rec["kind"],
                    "label": rec["label"],
                    "total_chars": rec["chars"],
                    "score": round(rrf_scores.get(doc_idx, 0.0), 5),
                    "bm25_score": round(bm25_scores.get(doc_idx, 0.0), 3),
                    "snippet": snippet,
                })
            return results

    @staticmethod
    def _best_window(text: str, q_toks: list[str], window_chars: int) -> str:
        if len(text) <= window_chars or not q_toks:
            return text[:window_chars]
        lower = text.lower()
        best_pos = 0
        best_hits = -1
        step = max(200, window_chars // 2)
        terms = set(q_toks)
        for pos in range(0, max(1, len(text) - window_chars // 2), step):
            seg = lower[pos : pos + window_chars]
            hits = sum(1 for t in terms if t in seg)
            if hits > best_hits:
                best_hits = hits
                best_pos = pos
        excerpt = text[best_pos : best_pos + window_chars]
        prefix = "..." if best_pos > 0 else ""
        suffix = "..." if best_pos + window_chars < len(text) else ""
        return f"{prefix}{excerpt}{suffix}"

    def drop_session(self) -> None:
        with self._lock:
            if self._remote_ephemeral_supported and self._principal_id:
                ephemeral_scope = f"session:{self._principal_id}:{self.session_slug}"
                self._http_json("POST", "/v1/memory/drop_scope", {"scope": ephemeral_scope}, timeout_s=1.5)
            self._chunks.clear()
            self._by_id.clear()
            self._by_sha256.clear()
            self._postings.clear()
            self._doc_lens.clear()
            self._total_doc_len = 0
            shutil.rmtree(self.session_dir, ignore_errors=True)

    def prune_expired_sessions(self) -> int:
        if not self.cache_root.is_dir():
            return 0
        cutoff = time.time() - self.ttl_hours * 3600.0
        removed = 0
        try:
            for child in self.cache_root.iterdir():
                if not child.is_dir() or child.name == self.session_slug:
                    continue
                try:
                    mtime = max((p.stat().st_mtime for p in child.iterdir()), default=child.stat().st_mtime)
                    if mtime < cutoff:
                        shutil.rmtree(child, ignore_errors=True)
                        removed += 1
                except OSError:
                    continue
        except OSError:
            pass
        return removed
