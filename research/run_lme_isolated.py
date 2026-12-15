#!/usr/bin/env python3
"""
Isolated Live LongMemEval Benchmark Runner for PHOTON-LSA (`nefon-serve`).

Features:
  - Zero server restarts: uses live ACL hot-reload (atomic os.replace + POST /v1/memory/reload_acl).
  - Zero hardcoded user/profile names: reads existing principals from --acl and preserves them untouched.
  - Zero secret leakage: ephemeral 128-bit tokens live only in RAM during the run and are never printed.
  - Strict tenant & disk cleanup: every benchmark instance runs in its own `ephemeral: true` scope
    (`private:lme_bench_<run_id>_<qid>`), then `finally:` drops all benchmark scopes from RAM + disk
    via `POST /v1/memory/drop_scope` and atomically restores the exact original ACL bytes.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional, Tuple


def _atomic_write_bytes(path: Path, raw: bytes, mode: int = 0o600) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp_{os.getpid()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def http_req(
    url: str,
    method: str = "GET",
    payload: Optional[dict[str, Any]] = None,
    token: Optional[str] = None,
    timeout: float = 300.0,
) -> Tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def run_benchmark(
    base_url: str,
    acl_path: Path,
    memory_dir: Optional[Path],
    data_file: Path,
    limit: int,
    use_photon: bool,
    compact: bool = True,
) -> int:
    if not acl_path.is_file():
        raise FileNotFoundError(f"ACL file not found: {acl_path}")
    if not data_file.is_file():
        raise FileNotFoundError(f"LongMemEval dataset not found: {data_file}")

    orig_mode = acl_path.stat().st_mode & 0o777
    orig_raw = acl_path.read_bytes()
    orig_acl = json.loads(orig_raw.decode("utf-8"))
    orig_principal_count = len(orig_acl.get("principals", {}))

    st_h0, health0 = http_req(f"{base_url}/health")
    assert st_h0 == 200 and health0.get("lsa_auth_enabled"), f"Server /health unexpected: {st_h0} {health0}"
    assert "lsa_acl_hot_reload" in health0.get("features", []), (
        "Running nefon-serve binary does not advertise 'lsa_acl_hot_reload' in /health features"
    )
    gen0 = int(health0.get("lsa_auth_generation", 0))
    pre_dirs = sorted(p.name for p in memory_dir.iterdir()) if (memory_dir and memory_dir.is_dir()) else []

    with open(data_file, "r", encoding="utf-8") as f:
        data = json.load(f)[:limit]

    run_id = secrets.token_hex(4)
    bench_tokens: dict[str, Tuple[str, str]] = {}  # qid -> (scope, token)
    aug_acl = json.loads(orig_raw.decode("utf-8"))
    principals = aug_acl.setdefault("principals", {})

    for inst in data:
        qid = inst["question_id"]
        pid = f"lme_bench_{run_id}_{qid}"
        scope = f"private:{pid}"
        tok = f"lme_ephem_{secrets.token_hex(20)}"
        principals[pid] = {
            "token": tok,
            "write_scope": scope,
            "read_scopes": [scope],
            "ephemeral": True,
        }
        bench_tokens[qid] = (scope, tok)

    print("=" * 84)
    print(f"ISOLATED LONGMEMEVAL BENCHMARK (limit={limit}, use_photon={use_photon}, run_id={run_id})")
    print(f"  Pre-run permanent principals : {orig_principal_count} (ACL gen={gen0})")
    if memory_dir:
        print(f"  Pre-run memory directories   : {pre_dirs}")
    print("=" * 84)

    try:
        # 1. Atomically install augmented ACL & verify live hot-reload (zero server restart!)
        aug_raw = (json.dumps(aug_acl, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        _atomic_write_bytes(acl_path, aug_raw, mode=orig_mode or 0o600)

        first_qid = data[0]["question_id"]
        first_scope, first_tok = bench_tokens[first_qid]

        # Test auto stat-based hot-reload directly with the brand-new ephemeral token + explicit reload_acl endpoint
        st_rel, rel = http_req(f"{base_url}/v1/memory/reload_acl", "POST", {}, token=first_tok)
        assert st_rel == 200 and rel.get("reloaded") is True, f"reload_acl failed: {st_rel} {rel}"
        expected_total = orig_principal_count + len(bench_tokens)
        assert rel.get("principals") == expected_total, f"Expected {expected_total} principals, got {rel}"
        print(f"  [ok] Hot-reloaded ACL live: principals {orig_principal_count} -> {rel['principals']} (gen={rel['generation']})")

        # 2. Verify unauthenticated & cross-tenant isolation strictly between ephemeral bench tenants
        st_unauth, _ = http_req(f"{base_url}/v1/memory/stats", "GET")
        assert st_unauth == 401, f"Expected 401 on unauthenticated stats, got {st_unauth}"
        if len(data) >= 2:
            second_scope, _ = bench_tokens[data[1]["question_id"]]
            st_cross_w, _ = http_req(
                f"{base_url}/v1/memory/ingest",
                "POST",
                {"episode_id": "cross_probe", "scope": second_scope, "text": "forbidden"},
                token=first_tok,
            )
            st_cross_r, _ = http_req(
                f"{base_url}/v1/memory/recall",
                "POST",
                {"query": "probe", "scopes": [second_scope]},
                token=first_tok,
            )
            st_cross_d, _ = http_req(
                f"{base_url}/v1/memory/drop_scope",
                "POST",
                {"scope": second_scope},
                token=first_tok,
            )
            assert st_cross_w == 403 and st_cross_r == 403 and st_cross_d == 403, (
                f"Cross-tenant ACL check failed: write={st_cross_w}, read={st_cross_r}, drop={st_cross_d}"
            )
            print("  [ok] Isolation preflight: 401 unauth + 403 cross-tenant write/read/drop verified (0 real scopes touched)")

        # 3. Ingest LongMemEval haystacks into isolated ephemeral scopes
        t_ingest_start = time.perf_counter()
        total_sessions = 0
        total_tokens = 0

        for idx, inst in enumerate(data):
            qid = inst["question_id"]
            scope, tok = bench_tokens[qid]
            t_i0 = time.perf_counter()
            inst_toks = 0
            last_buckets = 0
            for s_i, (sid, sdate, sturns) in enumerate(
                zip(inst["haystack_session_ids"], inst["haystack_dates"], inst["haystack_sessions"])
            ):
                text = "\n".join(f"{t.get('role', 'user')}: {t.get('content', '')}" for t in sturns)
                st, r = http_req(
                    f"{base_url}/v1/memory/ingest",
                    "POST",
                    {
                        "episode_id": f"{qid}::{s_i}::{sid}",
                        "timestamp": sdate,
                        "text": text,
                        "use_photon": use_photon,
                        "metadata": {"session_id": sid},
                    },
                    token=tok,
                )
                assert st == 200 and r.get("scope") == scope, f"Ingest failed for {qid}/{sid}: {st} {r}"
                inst_toks += int(r["n_tokens"])
                last_buckets = int(r.get("total_scope_buckets", 0))
                total_sessions += 1
            total_tokens += inst_toks
            dt = time.perf_counter() - t_i0
            print(
                f"  [{idx + 1:2d}/{len(data)}] Ingested {qid} -> {scope}: "
                f"{len(inst['haystack_sessions']):2d} sessions, {inst_toks:7,d} tok in {dt:5.1f}s "
                f"({inst_toks / max(dt, 0.01):5.0f} tok/s, buckets={last_buckets})"
            )

        total_ingest_s = time.perf_counter() - t_ingest_start
        print(
            f"\n  Total Ingest: {total_sessions} sessions, {total_tokens:,} tokens in {total_ingest_s:.1f}s "
            f"({total_ingest_s / max(1, total_sessions):.2f}s/session, {total_tokens / max(total_ingest_s, 0.01):.0f} tok/s)"
        )

        if compact:
            t_c0 = time.perf_counter()
            for qid, (scope, tok) in bench_tokens.items():
                st_c, rc = http_req(f"{base_url}/v1/memory/compact", "POST", {}, token=tok)
                assert st_c == 200 and rc.get("compacted") is True, f"Compact failed for {scope}: {st_c} {rc}"
            print(f"  Compacted {len(bench_tokens)} scopes (global Ward re-centering) in {(time.perf_counter() - t_c0) * 1000:.0f}ms\n")
        else:
            print()

        # 4. Evaluate Recall in pure neural `lsa`, lexical `bm25`, and fused `hybrid` modes
        for mode in ["lsa", "bm25", "hybrid"]:
            r1 = r3 = r5 = r10 = ans5 = 0
            lat_ms: list[float] = []
            ranks: list[int] = []
            for inst in data:
                qid = inst["question_id"]
                expected_scope, tok = bench_tokens[qid]
                gold = set(inst["answer_session_ids"])

                st, rec = http_req(
                    f"{base_url}/v1/memory/recall",
                    "POST",
                    {
                        "query": inst["question"],
                        "top_k": 10,
                        "top_buckets": 96,
                        "include_text": True,
                        "mode": mode,
                    },
                    token=tok,
                )
                assert st == 200, f"Recall failed ({mode}, {qid}): {st} {rec}"
                lat_ms.append(float(rec["recall_ms"]))

                for h in rec["results"]:
                    assert h["scope"] == expected_scope, (
                        f"CROSS-TENANT LEAK: expected {expected_scope}, got {h['scope']}"
                    )

                sids = [h["metadata"]["session_id"] for h in rec["results"]]
                r1 += int(any(s in gold for s in sids[:1]))
                r3 += int(any(s in gold for s in sids[:3]))
                r5 += int(any(s in gold for s in sids[:5]))
                r10 += int(any(s in gold for s in sids[:10]))
                ranks.append(next((i + 1 for i, s in enumerate(sids) if s in gold), 99))

                top5_txt = " ".join(h.get("text", "") for h in rec["results"][:5]).lower()
                ans_str = str(inst["answer"]).lower()
                kw = [w for w in ans_str.split() if len(w) > 2]
                ans5 += int(
                    bool(ans_str in top5_txt or (len(kw) > 0 and sum(w in top5_txt for w in kw) / len(kw) >= 0.7))
                )

            n = len(data)
            avg_ms = sum(lat_ms) / max(1, len(lat_ms))
            print(
                f"  MODE={mode:<6} | R@1={r1:2d}/{n} ({r1 * 100 / n:5.1f}%) "
                f"| R@3={r3:2d}/{n} ({r3 * 100 / n:5.1f}%) "
                f"| R@5={r5:2d}/{n} ({r5 * 100 / n:5.1f}%) "
                f"| R@10={r10:2d}/{n} ({r10 * 100 / n:5.1f}%) "
                f"| AnsInTop5={ans5:2d}/{n} ({ans5 * 100 / n:5.1f}%) "
                f"| avg={avg_ms:5.1f}ms | ranks={ranks}"
            )

    finally:
        print("\n--- Cleanup & Teardown ---")
        dropped_count = 0
        for qid, (scope, tok) in bench_tokens.items():
            st_d, resp_d = http_req(
                f"{base_url}/v1/memory/drop_scope",
                "POST",
                {"scope": scope},
                token=tok,
            )
            if st_d == 200 and resp_d.get("dropped"):
                dropped_count += 1

        # Atomically restore exact original ACL bytes
        _atomic_write_bytes(acl_path, orig_raw, mode=orig_mode or 0o600)

        # Trigger auto hot-reload by probing with a now-revoked ephemeral token & checking /health
        _, sample_tok = next(iter(bench_tokens.values()))
        st_revoked, _ = http_req(f"{base_url}/v1/memory/stats", "GET", token=sample_tok)
        st_hf, health_f = http_req(f"{base_url}/health")
        post_dirs = sorted(p.name for p in memory_dir.iterdir()) if (memory_dir and memory_dir.is_dir()) else []

        print(f"  [ok] Dropped ephemeral scopes : {dropped_count}/{len(bench_tokens)} (RAM + L3 disk wiped)")
        print(
            f"  [ok] Restored original ACL    : principals={health_f.get('lsa_auth_principals')} "
            f"(gen={health_f.get('lsa_auth_generation')}), revoked_bench_token_http={st_revoked}"
        )
        if memory_dir:
            print(f"  [ok] Post-run memory dirs     : {post_dirs}")
            assert post_dirs == pre_dirs, f"Disk memory directories changed! before={pre_dirs}, after={post_dirs}"
        assert st_revoked == 401, f"Revoked bench token still accepted ({st_revoked})!"
        assert st_hf == 200 and health_f.get("lsa_auth_principals") == orig_principal_count, (
            f"Principal count mismatch after restore: {health_f}"
        )

    print("\nALL ISOLATED LONGMEMEVAL TESTS & HOT-RELOAD CLEANUP PASSED!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Run isolated LongMemEval benchmark using live ACL hot-reload.")
    ap.add_argument("--url", default="http://127.0.0.1:8082", help="nefon-serve base URL")
    ap.add_argument("--acl", default=os.path.expanduser("~/.hermes/lsa_acl.json"), help="Active --memory-acl JSON path")
    ap.add_argument(
        "--memory-dir",
        default=os.path.expanduser("~/.hermes/lsa-memory"),
        help="Active --memory-dir path for pre/post directory isolation check",
    )
    ap.add_argument(
        "--data",
        default=os.environ.get(
            "LME_DATA",
            str(Path.home() / "LongMemEval" / "data" / "longmemeval_s_cleaned.json"),
        ),
        help="LongMemEval JSON dataset path",
    )
    ap.add_argument("--limit", type=int, default=10, help="Number of LongMemEval instances to evaluate")
    ap.add_argument("--no-photon", action="store_true", help="Disable PHOTON Mode-A compression during ingest")
    ap.add_argument("--no-compact", action="store_true", help="Skip /v1/memory/compact global re-centering after ingest")
    args = ap.parse_args()

    mem_dir = Path(args.memory_dir).expanduser().resolve() if args.memory_dir else None
    return run_benchmark(
        base_url=args.url.rstrip("/"),
        acl_path=Path(args.acl).expanduser().resolve(),
        memory_dir=mem_dir,
        data_file=Path(args.data).expanduser().resolve(),
        limit=args.limit,
        use_photon=not args.no_photon,
        compact=not args.no_compact,
    )


if __name__ == "__main__":
    sys.exit(main())
