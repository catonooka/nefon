#!/usr/bin/env python3
"""
Generic, parameterized migration tool: Neocortex2 (Neo4j) -> PHOTON-LSA (`nefon-serve`).

Filters out benchmark artifacts (e.g. `lme_*`), cron/system noise, trivial micro-pings,
and exact duplicates; groups clean episodes & entity facts into dense, dated episodes
and ingests them into the target profile's PHOTON-LSA `write_scope` via `/v1/memory/ingest`.

Zero hardcoded usernames or profile names!
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any


NOISE_SUBSTRINGS = (
    "[IMPORTANT: You are running as a scheduled cron job",
    "[IMPORTANT: Background process",
    "[INTERNAL NOTIFICATION",
    "[CONTEXT COMPACTION",
    "Review the conversation above and update the skill library",
    "Cronjob Response:",
    "Context is over the compression threshold",
    "Выполни фоновое обслуживание графа Neocortex2",
    "Run the temporal decay cycle for Neocortex2",
    "Nightly DB Backup",
    "assistant: A Fighter in Dungeons and Dragons",
)

TRIVIAL_EXACT = frozenset({
    "ок", "да", "нет", "привет", "спасибо", "ты тут?", "ты тут", "и как там?",
    "как там?", "как там тест?", "ну что?", "ну что? как там?", "поехали",
    "запускай", "давай", "давай пробовать", "стало хуже. да?", "перейди на русский пожалуйста",
    "ok", "yes", "no", "hi", "hello", "test", "ping",
})

MEM_CTX_RE = re.compile(r"<memory-context>.*?</memory-context>", re.DOTALL)


def is_clean_text(text: str, min_len: int = 25) -> bool:
    if not text:
        return False
    t = MEM_CTX_RE.sub("", text).strip()
    if len(t) < min_len:
        return False
    low = t.lower()
    if low in TRIVIAL_EXACT:
        return False
    for bad in NOISE_SUBSTRINGS:
        if bad in t:
            return False
    # Drop raw JSON/stacktrace blobs
    if t.startswith("Traceback (most recent call last):") or t.startswith("{\"statements\""):
        return False
    return True


def cypher(neo4j_url: str, user: str, password: str, stmt: str) -> list[dict[str, Any]]:
    url = neo4j_url.rstrip("/") + "/db/neo4j/tx/commit"
    auth = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
    body = json.dumps({"statements": [{"statement": stmt}]}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Basic {auth}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("errors"):
        raise RuntimeError(f"Neo4j Cypher error: {data['errors']}")
    cols = data["results"][0]["columns"]
    return [dict(zip(cols, r["row"])) for r in data["results"][0]["data"]]


def lsa_post(lsa_url: str, token: str, path: str, payload: dict[str, Any], timeout: int = 60) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        lsa_url.rstrip("/") + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def norm_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def build_migration_episodes(
    neo4j_url: str,
    neo4j_user: str,
    neo4j_pass: str,
    exclude_prefix: str,
    max_chunk_chars: int = 1600,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = defaultdict(int)
    seen_hashes: set[str] = set()
    episodes_out: list[dict[str, Any]] = []

    # 1. Clean Episodes grouped by date
    ep_rows = cypher(
        neo4j_url, neo4j_user, neo4j_pass,
        f"""
        MATCH (e:Episode)
        WHERE NOT toString(coalesce(e.id,'')) CONTAINS '{exclude_prefix}'
          AND NOT EXISTS {{ MATCH (e)-[:MENTIONS]->(n) WHERE toString(coalesce(n.id,'')) CONTAINS '{exclude_prefix}' }}
        OPTIONAL MATCH (e)-[:MENTIONS]->(m:Node)
        WHERE NOT m:Episode AND m.type <> 'Topic' AND NOT toString(coalesce(m.id,'')) CONTAINS '{exclude_prefix}'
        RETURN e.id AS id, coalesce(e.event_time, e.valid_from, '') AS ts,
               coalesce(e.valid_from, 'unknown') AS day, coalesce(e.text, '') AS text,
               collect(DISTINCT m.name)[0..6] AS entities
        ORDER BY day ASC, ts ASC
        """,
    )
    stats["neo4j_episodes_scanned"] = len(ep_rows)

    by_day: dict[str, list[str]] = defaultdict(list)
    for r in ep_rows:
        txt = MEM_CTX_RE.sub("", str(r["text"])).strip()
        if not is_clean_text(txt, min_len=25):
            stats["episodes_filtered_noise"] += 1
            continue
        h = norm_hash(txt)
        if h in seen_hashes:
            stats["episodes_filtered_dup"] += 1
            continue
        seen_hashes.add(h)
        ents = [str(x) for x in (r["entities"] or []) if x and not str(x).startswith("2026-")]
        ent_tag = f" [entities: {', '.join(ents[:5])}]" if ents else ""
        ts_lbl = str(r["ts"] or r["day"])[:16]
        by_day[str(r["day"])[:10]].append(f"- ({ts_lbl}){ent_tag} {txt}")
        stats["episodes_kept"] += 1

    # Pack day lines into dense chunks (~1600 chars)
    for day in sorted(by_day.keys()):
        lines = by_day[day]
        buf: list[str] = []
        buf_len = 0
        part = 1
        for line in lines:
            if buf and buf_len + len(line) + 1 > max_chunk_chars:
                episodes_out.append({
                    "episode_id": f"neo4j_ep_{day}_p{part}",
                    "timestamp": day,
                    "text": f"Migrated Neocortex2 daily memory log ({day}, part {part}):\n" + "\n".join(buf),
                    "metadata": {"source": "neocortex2_migration", "kind": "episodes", "day": day, "part": part},
                })
                buf = []
                buf_len = 0
                part += 1
            buf.append(line)
            buf_len += len(line) + 1
        if buf:
            episodes_out.append({
                "episode_id": f"neo4j_ep_{day}_p{part}",
                "timestamp": day,
                "text": f"Migrated Neocortex2 daily memory log ({day}, part {part}):\n" + "\n".join(buf),
                "metadata": {"source": "neocortex2_migration", "kind": "episodes", "day": day, "part": part},
            })

    # 2. Clean Facts (deduplicated against episodes!)
    fact_rows = cypher(
        neo4j_url, neo4j_user, neo4j_pass,
        f"""
        MATCH (n:Node)-[:HAS_FACT]->(f:Fact)
        WHERE NOT toString(coalesce(n.id,'')) CONTAINS '{exclude_prefix}'
          AND coalesce(f.status, 'ACTIVE') = 'ACTIVE'
        RETURN f.id AS id, coalesce(f.t_created, '') AS ts,
               coalesce(n.name, '') AS entity, coalesce(n.type, '') AS etype,
               coalesce(f.content, '') AS content
        ORDER BY ts ASC
        """,
    )
    stats["neo4j_facts_scanned"] = len(fact_rows)

    facts_by_day: dict[str, list[str]] = defaultdict(list)
    for r in fact_rows:
        txt = MEM_CTX_RE.sub("", str(r["content"])).strip()
        if not is_clean_text(txt, min_len=25):
            stats["facts_filtered_noise"] += 1
            continue
        h = norm_hash(txt)
        if h in seen_hashes:
            stats["facts_filtered_dup"] += 1
            continue
        seen_hashes.add(h)
        day = str(r["ts"] or "unknown")[:10]
        ent = f"{r['etype']}:{r['entity']}" if r["entity"] else "Fact"
        facts_by_day[day].append(f"- [{ent}] {txt}")
        stats["facts_kept"] += 1

    for day in sorted(facts_by_day.keys()):
        lines = facts_by_day[day]
        buf, buf_len, part = [], 0, 1
        for line in lines:
            if buf and buf_len + len(line) + 1 > max_chunk_chars:
                episodes_out.append({
                    "episode_id": f"neo4j_fact_{day}_p{part}",
                    "timestamp": day,
                    "text": f"Migrated Neocortex2 entity facts ({day}, part {part}):\n" + "\n".join(buf),
                    "metadata": {"source": "neocortex2_migration", "kind": "facts", "day": day, "part": part},
                })
                buf, buf_len, part = [], 0, part + 1
            buf.append(line)
            buf_len += len(line) + 1
        if buf:
            episodes_out.append({
                "episode_id": f"neo4j_fact_{day}_p{part}",
                "timestamp": day,
                "text": f"Migrated Neocortex2 entity facts ({day}, part {part}):\n" + "\n".join(buf),
                "metadata": {"source": "neocortex2_migration", "kind": "facts", "day": day, "part": part},
            })

    # 3. Clean Community summaries (meaningful clusters with >= 3 entities)
    comm_rows = cypher(
        neo4j_url, neo4j_user, neo4j_pass,
        f"""
        MATCH (c:Community)
        WHERE NOT EXISTS {{ MATCH (c)-[:CONTAINS]->(n) WHERE toString(coalesce(n.id,'')) CONTAINS '{exclude_prefix}' }}
          AND coalesce(c.entity_count, 0) >= 3
          AND size(coalesce(c.summary, '')) >= 60
        RETURN c.id AS id, coalesce(c.valid_from, '') AS dt,
               coalesce(c.entity_count, 0) AS ec, c.summary AS summary
        ORDER BY ec DESC
        """,
    )
    stats["neo4j_communities_scanned"] = len(comm_rows)
    for r in comm_rows:
        s = str(r["summary"]).strip()
        if not is_clean_text(s, min_len=60):
            stats["communities_filtered"] += 1
            continue
        h = norm_hash(s)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        stats["communities_kept"] += 1
        episodes_out.append({
            "episode_id": f"neo4j_comm_{r['id']}",
            "timestamp": str(r["dt"] or "2026-12-13"),
            "text": f"Migrated Neocortex2 thematic community summary ({r['ec']} entities):\n{s}",
            "metadata": {"source": "neocortex2_migration", "kind": "community", "entity_count": r["ec"]},
        })

    return episodes_out, dict(stats)


def main() -> None:
    ap = argparse.ArgumentParser(description="Migrate clean Neocortex2 Neo4j facts into PHOTON-LSA.")
    ap.add_argument("--neo4j-url", default="http://127.0.0.1:7474")
    ap.add_argument("--neo4j-user", default="neo4j")
    ap.add_argument("--neo4j-pass", default="password")
    ap.add_argument("--lsa-config", required=True, help="Path to profile lsa_memory.json (url + token)")
    ap.add_argument("--lsa-url", default="", help="Optional URL override")
    ap.add_argument("--exclude-prefix", default="lme_", help="Benchmark/test ID prefix to exclude")
    ap.add_argument("--max-chunk-chars", type=int, default=1600)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--compact", action="store_true", help="Call /v1/memory/compact after migration")
    args = ap.parse_args()

    cfg = json.loads(Path(args.lsa_config).expanduser().read_text(encoding="utf-8"))
    lsa_url = (args.lsa_url or cfg["url"]).rstrip("/")
    token = cfg["token"]

    episodes, stats = build_migration_episodes(
        args.neo4j_url, args.neo4j_user, args.neo4j_pass,
        args.exclude_prefix, args.max_chunk_chars,
    )
    print("Migration filter stats:", json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"Prepared {len(episodes)} dense episodes ({sum(len(e['text']) for e in episodes):,} chars total).")

    if args.dry_run:
        print("\nSample episodes (first 3):")
        for e in episodes[:3]:
            print(f"  [{e['episode_id']}] ({e['timestamp']}) {e['text'][:180].replace(chr(10), ' ')}...")
        return

    t0 = time.perf_counter()
    ok = 0
    total_toks = 0
    for i, ep in enumerate(episodes, 1):
        st, resp = lsa_post(lsa_url, token, "/v1/memory/ingest", {
            "episode_id": ep["episode_id"],
            "timestamp": ep["timestamp"],
            "text": ep["text"],
            "use_photon": True,
            "metadata": ep["metadata"],
        })
        if st != 200:
            print(f"  [ERR] {ep['episode_id']}: HTTP {st} {resp}")
            continue
        ok += 1
        total_toks += int(resp.get("n_tokens", 0))
        if i % 25 == 0 or i == len(episodes):
            print(f"  [{i}/{len(episodes)}] ingested ({total_toks:,} tokens, scope={resp.get('scope')})")

    dt = time.perf_counter() - t0
    print(f"Ingested {ok}/{len(episodes)} episodes ({total_toks:,} tokens) in {dt:.1f}s ({total_toks/max(dt,0.01):.0f} tok/s).")

    if args.compact:
        st, cr = lsa_post(lsa_url, token, "/v1/memory/compact", {})
        print(f"Compact: HTTP {st} {cr}")


if __name__ == "__main__":
    main()
