#!/usr/bin/env python3
"""
Phase-1 Live GPU End-to-End Verification Suite for PHOTON-LSA Multi-Tenant Memory.

Tests against a live `nefon-serve` instance with `--memory-dir` + `--memory-acl`:
  Suite 1 — Multi-Tenant Security & Isolation (HTTP):
    - 401 on missing/bad Bearer token (on /v1/memory/* AND /v1/chat/completions)
    - 403 on cross-tenant write (`bob` -> `private:alice`)
    - 403 on cross-tenant read (`bob` requesting `scopes: ["private:alice"]`)
    - 0 hits when `bob` queries `alice`'s exact secret keywords (EN + Cyrillic!)
    - 404 on direct GET /v1/memory/episode/<alice_ep_id> by `bob` (MemClaw check!)
    - Shared `shared:team` scope readable by both `alice` and `bob`
    - Tombstone (`/v1/memory/forget/<id>`) blocks cross-tenant delete & removes from recall
    - Live `/v1/chat/completions` with Bearer auth + KVGov Boundary Salting works cleanly
  Suite 2 — Live LongMemEval Benchmark (N instances, each isolated as its own tenant!):
    - Calls real `POST /v1/memory/ingest` (with PHOTON Mode-A!) on every session
    - Calls real `POST /v1/memory/recall` in BOTH `lsa` (pure neural) and `hybrid` (LSA+BM25) modes
    - Verifies 0 cross-tenant leaks across all N tenants + prints Recall@1/@3/@5/@10 + latency!
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def http_req(url: str, method: str = "GET", body=None, token: str | None = None, timeout: int = 120):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def run_security_suite(base_url: str, acl: dict) -> None:
    print("\n" + "=" * 84)
    print("SUITE 1: MULTI-TENANT SECURITY, ACL & ISOLATION (LIVE GPU HTTP)")
    print("=" * 84)
    t_alice = acl["principals"]["alice"]["token"]
    t_bob   = acl["principals"]["bob"]["token"]
    t_team  = acl["principals"]["team"]["token"]

    # 1. Health check
    st, h = http_req(f"{base_url}/health")
    assert st == 200 and h.get("lsa_memory_enabled") and h.get("lsa_auth_enabled"), f"Bad health: {st} {h}"
    print(f"  [ok] /health: version={h['version']} features={h['features']}")

    # 2. 401 checks (memory + chat)
    st, _ = http_req(f"{base_url}/v1/memory/stats", "GET", token=None)
    assert st == 401, f"Expected 401 on missing token, got {st}"
    st, _ = http_req(f"{base_url}/v1/memory/stats", "GET", token="bad_token_xxx")
    assert st == 401, f"Expected 401 on bad token, got {st}"
    st, _ = http_req(f"{base_url}/v1/chat/completions", "POST",
                     {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}, token=None)
    assert st == 401, f"Expected 401 on unauth chat, got {st}"
    print("  [ok] 401 Unauthorized enforced uniformly on /v1/memory/* and /v1/chat/completions")

    # 3. Ingest isolated secrets + shared team memory
    st, r_a = http_req(f"{base_url}/v1/memory/ingest", "POST", {
        "episode_id": "sec_alice_01",
        "timestamp": "2026-12-13 20:00",
        "text": "Личная заметка Алисы: секретный проект Квазар-774 и конфиг кластера."
    }, token=t_alice)
    assert st == 200 and r_a["scope"] == "private:alice", f"Alice ingest failed: {st} {r_a}"

    st, r_b = http_req(f"{base_url}/v1/memory/ingest", "POST", {
        "episode_id": "sec_bob_01",
        "timestamp": "2026-12-13 20:05",
        "text": "Боб записал: экзамен по физике в четверг и новый мод для сервера."
    }, token=t_bob)
    assert st == 200 and r_b["scope"] == "private:bob", f"Bob ingest failed: {st} {r_b}"

    st, r_t = http_req(f"{base_url}/v1/memory/ingest", "POST", {
        "episode_id": "sec_team_01",
        "timestamp": "2026-12-13 20:10",
        "text": "Командное расписание: стендап по релизу в 09:30 и ретроспектива в 18:00."
    }, token=t_team)
    assert st == 200 and r_t["scope"] == "shared:team", f"Team ingest failed: {st} {r_t}"
    print(f"  [ok] Ingested 3 scoped episodes (gpu_ms={r_a['gpu_ms']}, {r_b['gpu_ms']}, {r_t['gpu_ms']})")

    # 4. 403 Cross-tenant write & read attempts
    st, _ = http_req(f"{base_url}/v1/memory/ingest", "POST", {
        "scope": "private:alice", "text": "spoofed write"
    }, token=t_bob)
    assert st == 403, f"Expected 403 on cross-write, got {st}"

    st, _ = http_req(f"{base_url}/v1/memory/recall", "POST", {
        "query": "Квазар-774", "scopes": ["private:alice"]
    }, token=t_bob)
    assert st == 403, f"Expected 403 on cross-read scope, got {st}"
    print("  [ok] 403 Forbidden on cross-tenant write and cross-tenant scope read")

    # 5. Zero cross-tenant leakage on normal recall & direct GET-by-id (MemClaw check!)
    st, rec_b = http_req(f"{base_url}/v1/memory/recall", "POST", {
        "query": "секретный проект Квазар-774 кластера", "top_k": 10, "mode": "hybrid"
    }, token=t_bob)
    assert st == 200
    for hit in rec_b["results"]:
        assert hit["scope"] != "private:alice" and hit["episode_id"] != "sec_alice_01", f"LEAK: {hit}"

    st, _ = http_req(f"{base_url}/v1/memory/episode/sec_alice_01", "GET", token=t_bob)
    assert st == 404, f"Expected 404 (no existence oracle) on cross-GET, got {st}"

    st, ep_a = http_req(f"{base_url}/v1/memory/episode/sec_alice_01", "GET", token=t_alice)
    assert st == 200 and ep_a["episode_id"] == "sec_alice_01"
    print("  [ok] 0% cross-tenant leakage on /recall and direct GET /episode/:id")

    # 6. Shared team scope readable by Bob + Alice
    st, team_b = http_req(f"{base_url}/v1/memory/recall", "POST", {
        "query": "Когда проходит стендап и ретроспектива?", "top_k": 5, "mode": "hybrid"
    }, token=t_bob)
    assert st == 200 and team_b["results"] and team_b["results"][0]["episode_id"] == "sec_team_01", f"Team recall failed: {team_b}"
    print(f"  [ok] Shared team memory recalled by bob at #1 (recall_ms={team_b['recall_ms']}ms, gpu_q_ms={team_b['gpu_q_ms']}ms)")

    # 7. Forget (tombstone) isolation
    st, _ = http_req(f"{base_url}/v1/memory/forget/sec_alice_01", "POST", {}, token=t_bob)
    assert st == 404, f"Bob must not forget Alice's episode, got {st}"
    st, fg = http_req(f"{base_url}/v1/memory/forget/sec_alice_01", "POST", {}, token=t_alice)
    assert st == 200 and fg.get("forgotten") is True
    st, after_a = http_req(f"{base_url}/v1/memory/recall", "POST", {
        "query": "Квазар-774", "top_k": 5, "mode": "hybrid"
    }, token=t_alice)
    assert all(h["episode_id"] != "sec_alice_01" for h in after_a["results"]), f"Tombstoned episode returned: {after_a}"
    print("  [ok] Tombstone (/forget) isolated and immediately respected on recall")

    # 8. Live authenticated chat completion (exercises KVGov Boundary Salting path)
    st, chat_r = http_req(f"{base_url}/v1/chat/completions", "POST", {
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Reply with one word: OK"}
        ],
        "max_tokens": 16,
        "temperature": 0.0
    }, token=t_alice)
    assert st == 200 and chat_r.get("choices"), f"Chat completion failed: {st} {chat_r}"
    print("  [ok] Authenticated /v1/chat/completions with KVGov Boundary Salting succeeded")


def run_lme_live_suite(base_url: str, acl: dict, data_file: str, limit: int, use_photon: bool) -> None:
    print("\n" + "=" * 84)
    print(f"SUITE 2: LIVE LONGMEMEVAL OVER HTTP (limit={limit}, use_photon={use_photon})")
    print("=" * 84)
    with open(data_file, "r", encoding="utf-8") as f:
        data = json.load(f)[:limit]

    t_ingest_start = time.perf_counter()
    total_sessions = 0
    total_tokens = 0

    for idx, inst in enumerate(data):
        qid = inst["question_id"]
        tok = acl["principals"][f"lme_{qid}"]["token"]
        t_i0 = time.perf_counter()
        inst_toks = 0
        for s_i, (sid, sdate, sturns) in enumerate(zip(
            inst["haystack_session_ids"], inst["haystack_dates"], inst["haystack_sessions"]
        )):
            text = "\n".join(f"{t.get('role','user')}: {t.get('content','')}" for t in sturns)
            st, r = http_req(f"{base_url}/v1/memory/ingest", "POST", {
                "episode_id": f"{qid}::{s_i}::{sid}",
                "timestamp": sdate,
                "text": text,
                "use_photon": use_photon,
                "metadata": {"session_id": sid}
            }, token=tok)
            assert st == 200, f"Ingest failed for {qid}/{sid}: {st} {r}"
            inst_toks += r["n_tokens"]
            total_sessions += 1
        total_tokens += inst_toks
        dt = time.perf_counter() - t_i0
        print(f"  [{idx+1}/{limit}] Ingested {qid}: {len(inst['haystack_sessions'])} sessions, "
              f"{inst_toks:,} tok in {dt:.1f}s ({inst_toks/max(dt,0.01):.0f} tok/s, buckets={r['total_scope_buckets']})")

    total_ingest_s = time.perf_counter() - t_ingest_start
    print(f"\nTotal Ingest: {total_sessions} sessions, {total_tokens:,} tokens in {total_ingest_s:.1f}s "
          f"({total_ingest_s/max(1,total_sessions):.2f}s/session, {total_tokens/max(total_ingest_s,0.01):.0f} tok/s)")

    # Recall evaluation in BOTH pure neural `lsa` mode and `hybrid` (LSA+BM25) mode
    for mode in ["lsa", "hybrid"]:
        r1 = r3 = r5 = r10 = ans5 = 0
        lat_ms = []
        ranks = []
        for inst in data:
            qid = inst["question_id"]
            tok = acl["principals"][f"lme_{qid}"]["token"]
            gold = set(inst["answer_session_ids"])
            expected_ns = f"private:lme_{qid}"

            st, rec = http_req(f"{base_url}/v1/memory/recall", "POST", {
                "query": inst["question"],
                "top_k": 10,
                "top_buckets": 96,
                "include_text": True,
                "mode": mode,
            }, token=tok)
            assert st == 200, f"Recall failed: {st} {rec}"
            lat_ms.append(rec["recall_ms"])

            # Strict cross-tenant check on every single returned hit!
            for h in rec["results"]:
                assert h["scope"] == expected_ns, f"CROSS-TENANT LEAK: expected {expected_ns}, got {h['scope']}"

            sids = [h["metadata"]["session_id"] for h in rec["results"]]
            r1  += int(any(s in gold for s in sids[:1]))
            r3  += int(any(s in gold for s in sids[:3]))
            r5  += int(any(s in gold for s in sids[:5]))
            r10 += int(any(s in gold for s in sids[:10]))
            ranks.append(next((i + 1 for i, s in enumerate(sids) if s in gold), 99))

            top5_txt = " ".join(h.get("text", "") for h in rec["results"][:5]).lower()
            kw = [w for w in str(inst["answer"]).lower().split() if len(w) > 2]
            ans5 += int(bool(str(inst["answer"]).lower() in top5_txt or (len(kw) > 0 and sum(w in top5_txt for w in kw) / len(kw) >= 0.7)))

        n = len(data)
        avg_ms = sum(lat_ms) / max(1, len(lat_ms))
        print(f"  MODE={mode:<6} | R@1={r1}/{n} ({r1*100/n:5.1f}%) | R@3={r3}/{n} ({r3*100/n:5.1f}%) "
              f"| R@5={r5}/{n} ({r5*100/n:5.1f}%) | R@10={r10}/{n} ({r10*100/n:5.1f}%) "
              f"| AnsInTop5={ans5}/{n} ({ans5*100/n:5.1f}%) | avg_recall={avg_ms:.1f}ms | ranks={ranks}")


def main():
    default_lme = os.environ.get(
        "LME_DATA",
        str(Path.home() / "LongMemEval" / "data" / "longmemeval_s_cleaned.json"),
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8912")
    ap.add_argument("--acl", required=True)
    ap.add_argument("--data", default=default_lme)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--no-photon", action="store_true")
    args = ap.parse_args()

    with open(args.acl, "r", encoding="utf-8") as f:
        acl = json.load(f)

    run_security_suite(args.url, acl)
    run_lme_live_suite(args.url, acl, args.data, args.limit, use_photon=not args.no_photon)
    print("\nALL PHASE-1 LIVE E2E TESTS PASSED (0 CROSS-TENANT LEAKS)!")


if __name__ == "__main__":
    main()
