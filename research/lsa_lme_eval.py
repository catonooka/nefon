#!/usr/bin/env python3
"""
Stage-0 Proof-of-Concept: Training-Free LSA (Ward Tree + Shapes) over Qwen4 QSA
pre-RoPE `idx_pool` keys vs Neocortex2 on LongMemEval (first N instances).

Two phases:
  1. `--prepare`: reads LongMemEval JSON -> writes namespace-isolated JSONL for `nefon-lsa-dump`
                  plus ground-truth metadata (`lme_meta.json`).
  2. `--eval`:    loads `keys_f16.bin` + `queries_f16.bin` + `manifest.json` produced by
                  `nefon-lsa-dump`, builds strictly per-namespace LSA Ward Trees (zero cross-user
                  bucket sharing), verifies namespace isolation, and compares:
                    - Flat QSA Indexer (pre-RoPE 128d, pure NoPE 64d [64:128], fixed-offset RoPE)
                    - Training-Free LSA Ward Tree (Level-0 Ward buckets + Level-1/2 hierarchy + Shape)
                  reporting Session Recall@1/3/5/10 and Answer-Text Recall@K.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

# Optional local latent-sparse-attention checkout for Stage-0 comparison
LSA_SRC = os.environ.get("LSA_SRC", str(Path.home() / "llm" / "latent-sparse-attention" / "src"))
if os.path.isdir(LSA_SRC) and LSA_SRC not in sys.path:
    sys.path.insert(0, LSA_SRC)


def format_session_text(session_turns, session_date: str, namespace: str) -> str:
    header = f"[Episode {session_date} | user: {namespace}]"
    parts = [header]
    for turn in session_turns:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def prepare_dataset(data_file: str, limit: int, out_jsonl: str, out_meta: str) -> None:
    with open(data_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    subset = data[:limit]
    meta = []
    n_sessions = 0

    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for inst in subset:
            qid = inst["question_id"]
            ns = f"lme_user_{qid}"  # strict per-instance tenant isolation
            sess_ids = inst["haystack_session_ids"]
            sess_dates = inst["haystack_dates"]
            sessions = inst["haystack_sessions"]
            ans_sids = set(inst.get("answer_session_ids", []))

            meta.append({
                "question_id": qid,
                "namespace": ns,
                "question_type": inst.get("question_type", ""),
                "question": inst["question"],
                "question_date": inst.get("question_date", ""),
                "expected_answer": str(inst["answer"]),
                "answer_session_ids": list(ans_sids),
                "num_sessions": len(sessions),
            })

            for s_idx, (sid, sdate, sturns) in enumerate(zip(sess_ids, sess_dates, sessions)):
                rec = {
                    "id": f"{qid}::{s_idx}::{sid}",
                    "namespace": ns,
                    "kind": "session",
                    "text": format_session_text(sturns, sdate, ns),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_sessions += 1

            # Query formatted cleanly as a user turn with date context
            q_text = f"[Query {inst.get('question_date', '')} | user: {ns}]\nuser: {inst['question']}\nassistant:"
            fout.write(json.dumps({
                "id": f"{qid}::query",
                "namespace": ns,
                "kind": "query",
                "text": q_text,
            }, ensure_ascii=False) + "\n")

    with open(out_meta, "w", encoding="utf-8") as fm:
        json.dump(meta, fm, indent=2, ensure_ascii=False)

    print(f"Prepared {len(subset)} instances ({n_sessions} sessions + {len(subset)} queries)")
    print(f"  JSONL: {out_jsonl}")
    print(f"  Meta:  {out_meta}")


def apply_neox_rope_np(vec: np.ndarray, pos: float, rope_dim: int = 64, theta: float = 1e7) -> np.ndarray:
    """Apply forward NEOX partial RoPE on last dim [..., 128] at constant `pos`."""
    out = vec.copy()
    if pos == 0.0:
        return out
    half = rope_dim // 2
    pairs = np.arange(half, dtype=np.float64)
    inv_freq = theta ** (-2.0 * pairs / rope_dim)
    ang = pos * inv_freq
    cs = np.cos(ang).astype(np.float32)
    sn = np.sin(ang).astype(np.float32)
    x0 = vec[..., :half]
    x1 = vec[..., half:rope_dim]
    out[..., :half] = x0 * cs - x1 * sn
    out[..., half:rope_dim] = x1 * cs + x0 * sn
    return out


def score_qsa_flat(q_nope: np.ndarray, k_nope: np.ndarray, geometry: str = "pre_rope_128") -> np.ndarray:
    """
    Score [10, n_q, 4, 128] queries against [10, n_blks, 128] keys using Qwen4's native
    ReLU-sum indexer formula: sum_{l, h} relu(dot(q[l, t, h], k[l, b])) / sqrt(D).
    Aggregates over query tokens (max over last-8 / all question tokens -> per-block score [n_blks]).
    """
    L, n_q, H, D = q_nope.shape
    n_blks = k_nope.shape[1]
    # Focus on the content tokens of the question (drop first 6 header tokens if longer)
    q_slice = q_nope[:, min(6, max(0, n_q - 4)):, :, :]  # [10, Tq, 4, 128]
    if geometry == "nope_64":
        q_use = q_slice[..., 64:128]
        k_use = k_nope[..., 64:128]
        scale = 1.0 / math.sqrt(64.0)
    elif geometry == "const_rope_4096":
        q_use = apply_neox_rope_np(q_slice, pos=4096.0)
        k_use = k_nope  # at pos=0 -> constant relative distance delta=4096
        scale = 1.0 / math.sqrt(128.0)
    else:  # pre_rope_128
        q_use = q_slice
        k_use = k_nope
        scale = 1.0 / math.sqrt(128.0)

    total_scores = np.zeros(n_blks, dtype=np.float32)
    for l in range(L):
        # q_l: [Tq*4, d], k_l: [n_blks, d]
        q_l = q_use[l].reshape(-1, q_use.shape[-1])
        dots = q_l @ k_use[l].T  # [Tq*4, n_blks]
        dots = np.maximum(dots, 0.0) * scale
        # Sum across 4 heads per query token, then mean over query tokens
        per_tok = dots.reshape(q_use.shape[1], H, n_blks).sum(axis=1)  # [Tq, n_blks]
        total_scores += per_tok.mean(axis=0)
    return total_scores


def score_lsa_ward_tree(
    q_nope: np.ndarray,
    k_nope: np.ndarray,
    geometry: str = "pre_rope_128",
    bucket_size: int = 16,
    pool_size: int = 4,
    top_buckets: int = 64,
    use_shapes: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Run REAL Training-Free LSA Ward Tree (`lsa.core.reference` + `lsa.core.hierarchy`)
    per QSA layer on unit-normalized pre-RoPE keys, strictly inside one user's namespace!
    Note: each k_nope entry is ALREADY a 4-token pooled QSA block, so bucket_size=16 blocks = 64 tokens!
    """
    import torch
    from lsa.core.reference import build_buckets, shape_buckets
    from lsa.core.shape import spread
    from lsa.core.hierarchy import build_hierarchy

    L, n_q, H, D = q_nope.shape
    n_blks = k_nope.shape[1]
    q_slice = q_nope[:, min(6, max(0, n_q - 4)):, :, :]

    if geometry == "nope_64":
        q_use = q_slice[..., 64:128]
        k_use = k_nope[..., 64:128]
    elif geometry == "const_rope_4096":
        q_use = apply_neox_rope_np(q_slice, pos=4096.0)
        k_use = k_nope
    else:
        q_use = q_slice
        k_use = k_nope

    # Cluster block size: multiple of bucket_size (e.g., 256 QSA blocks = 1024 tokens)
    cluster_block_size = 256
    bucket_cap = 2 * bucket_size
    n_closed = (n_blks // cluster_block_size) * cluster_block_size
    total_scores = np.zeros(n_blks, dtype=np.float32)

    stats = {"total_buckets_per_layer": 0, "node_levels": 0, "index_kib_10L_fp8": 0.0}

    for l in range(L):
        # Unit-normalize keys & queries (LSA contract)
        kt = torch.from_numpy(k_use[l]).float()
        kt_norm = kt / kt.norm(dim=1, keepdim=True).clamp_min(1e-12)

        qt = torch.from_numpy(q_use[l].reshape(-1, q_use.shape[-1])).float()
        qt_norm = qt / qt.norm(dim=1, keepdim=True).clamp_min(1e-12)

        if n_closed >= cluster_block_size:
            buckets = build_buckets(
                kt_norm[:n_closed],
                pool_size=pool_size,
                bucket_size=bucket_size,
                bucket_cap=bucket_cap,
                cluster_block_size=cluster_block_size,
                cluster_algorithm="ward",
            )
            n_b = buckets.bucket_centroids.shape[0]
            stats["total_buckets_per_layer"] = n_b
            stats["index_kib_10L_fp8"] = (10 * n_b * k_use.shape[-1]) / 1024.0

            # Build Level-1 hierarchy if enough buckets (node_bucket_size=4, block=16)
            node_bs = 4
            node_cbs = 16
            cand_bucket_mask = None
            if n_b >= node_cbs:
                hier = build_hierarchy(
                    kt_norm[:n_closed],
                    buckets,
                    top_level=1,
                    node_bucket_size=node_bs,
                    node_cluster_block_size=node_cbs,
                    node_cluster_algorithm="ward",
                )
                stats["node_levels"] = len(hier.node_centroids)
                if len(hier.node_centroids) > 0:
                    # Beam search over Level-1 node centroids using query mean per head
                    nc = hier.node_centroids[0]  # [N_nodes, d]
                    node_dots = (qt_norm @ nc.T).clamp_min(0.0).mean(dim=0)  # [N_nodes]
                    beam = min(max(top_buckets // node_bs * 2, 16), nc.shape[0])
                    top_nodes = torch.topk(node_dots, k=beam).indices
                    child_buckets = hier.children[0][top_nodes].reshape(-1)
                    covered = nc.shape[0] * node_bs
                    uncovered = torch.arange(covered, n_b, dtype=torch.long)
                    cand_buckets = torch.cat([child_buckets, uncovered])
                    cand_bucket_mask = torch.unique(cand_buckets)

            # Score candidate Level-0 buckets (centroid + optional rank-2 Shape spread!)
            c_idx = cand_bucket_mask if cand_bucket_mask is not None else torch.arange(n_b)
            cents = buckets.bucket_centroids[c_idx]  # [Nc, d]
            b_scores = (qt_norm @ cents.T)  # [Tq*4, Nc]
            if use_shapes:
                shapes = shape_buckets(kt_norm[:n_closed], buckets, rank=2)
                sp = spread(qt_norm, shapes)[:, c_idx]
                b_scores = b_scores + sp
            b_scores_agg = b_scores.clamp_min(0.0).mean(dim=0)  # [Nc]
            k_pick = min(top_buckets, c_idx.shape[0])
            picked_local = torch.topk(b_scores_agg, k=k_pick).indices
            picked_buckets = c_idx[picked_local]

            # Expand picked buckets -> exact member blocks -> exact ReLU-sum scoring ONLY on selected keys!
            members = buckets.bucket_members[picked_buckets].reshape(-1)
            members = members[members >= 0].long()
            # Also include trailing open partial block [n_closed..n_blks)
            if n_closed < n_blks:
                tail = torch.arange(n_closed, n_blks, dtype=torch.long)
                members = torch.cat([members, tail])
            members = torch.unique(members)

            sel_k = k_use[l][members.numpy()]
            dots = np.maximum(q_use[l].reshape(-1, q_use.shape[-1]) @ sel_k.T, 0.0) / math.sqrt(float(k_use.shape[-1]))
            per_tok = dots.reshape(q_use.shape[1], H, len(members)).sum(axis=1).mean(axis=0)
            total_scores[members.numpy()] += per_tok
        else:
            # Tiny namespace fallback
            dots = np.maximum(q_use[l].reshape(-1, q_use.shape[-1]) @ k_use[l].T, 0.0) / math.sqrt(float(k_use.shape[-1]))
            total_scores += dots.reshape(q_use.shape[1], H, n_blks).sum(axis=1).mean(axis=0)

    return total_scores, stats


def eval_dumped(dump_dir: str, meta_file: str) -> None:
    dump_path = Path(dump_dir)
    with open(dump_path / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    keys_mm = np.memmap(dump_path / "keys_f16.bin", dtype=np.float16, mode="r")
    queries_mm = np.memmap(dump_path / "queries_f16.bin", dtype=np.float16, mode="r")

    # Group strictly by namespace (hard tenant isolation!)
    sessions_by_ns: dict[str, list[dict]] = {}
    query_by_ns: dict[str, dict] = {}
    for item in manifest:
        ns = item["namespace"]
        if item["kind"] == "session":
            sessions_by_ns.setdefault(ns, []).append(item)
        elif item["kind"] == "query":
            query_by_ns[ns] = item

    # Sanity check: zero namespace overlap
    assert len(set(sessions_by_ns.keys())) == len(meta), "Namespace count mismatch!"

    configs = [
        ("Flat-QSA pre-RoPE 128d",    "flat", "pre_rope_128"),
        ("Flat-QSA pure-NoPE 64d",    "flat", "nope_64"),
        ("Flat-QSA const-RoPE 4096",  "flat", "const_rope_4096"),
        ("LSA-WardTree pre-RoPE 128d","lsa",  "pre_rope_128"),
        ("LSA-WardTree pure-NoPE 64d","lsa",  "nope_64"),
    ]

    summary = {name: {"r1": 0, "r3": 0, "r5": 0, "r10": 0, "ans_in_top5": 0, "ms": []} for name, _, _ in configs}

    for inst in meta:
        qid = inst["question_id"]
        ns = inst["namespace"]
        gold_sids = set(inst["answer_session_ids"])
        expected_kw = [w for w in inst["expected_answer"].lower().split() if len(w) > 2]

        s_items = sessions_by_ns[ns]
        q_item = query_by_ns[ns]

        # Enforce isolation: every session belongs strictly to `ns`
        for s in s_items:
            assert s["namespace"] == ns, f"CROSS-TENANT LEAK DETECTED: {s['namespace']} != {ns}"

        # Concatenate all session keys for THIS namespace only: [10, total_blks, 128]
        k_list = []
        blk_to_sid = []
        blk_texts = []
        for s in s_items:
            nb = s["n_blks"]
            off = s["offset_elems"]
            cnt = s["count_elems"]
            k_arr = np.asarray(keys_mm[off:off + cnt], dtype=np.float32).reshape(10, nb, 128)
            k_list.append(k_arr)
            sid = s["id"].split("::")[-1]
            blk_to_sid.extend([sid] * nb)
            blk_texts.extend(s["block_texts"])

        k_all = np.concatenate(k_list, axis=1)  # [10, total_blks, 128]
        q_off = q_item["offset_elems"]
        q_cnt = q_item["count_elems"]
        q_arr = np.asarray(queries_mm[q_off:q_off + q_cnt], dtype=np.float32).reshape(10, q_item["n_tokens"], 4, 128)

        print(f"\n=== [{qid}] ({k_all.shape[1]} blocks = {k_all.shape[1]*4} tok) Q: {inst['question']} | Ans: {inst['expected_answer']} ===")
        for name, mode, geom in configs:
            t0 = time.perf_counter()
            if mode == "flat":
                blk_scores = score_qsa_flat(q_arr, k_all, geometry=geom)
                st = {}
            else:
                blk_scores, st = score_lsa_ward_tree(q_arr, k_all, geometry=geom)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            summary[name]["ms"].append(elapsed_ms)

            # Rank sessions by top-3 block score sum (or max block score)
            sess_scores: dict[str, list[float]] = {}
            for b_i, sc in enumerate(blk_scores):
                if sc > 0.0:
                    sess_scores.setdefault(blk_to_sid[b_i], []).append(float(sc))
            ranked_sids = sorted(
                sess_scores.keys(),
                key=lambda s: sum(sorted(sess_scores[s], reverse=True)[:4]),
                reverse=True,
            )

            hit1  = int(any(s in gold_sids for s in ranked_sids[:1]))
            hit3  = int(any(s in gold_sids for s in ranked_sids[:3]))
            hit5  = int(any(s in gold_sids for s in ranked_sids[:5]))
            hit10 = int(any(s in gold_sids for s in ranked_sids[:10]))

            # Check if expected answer keywords appear in the top-32 retrieved blocks (+-4 block window)
            top_blks = np.argsort(blk_scores)[::-1][:32]
            retrieved_ctx = []
            for tb in top_blks:
                lo = max(0, int(tb) - 4)
                hi = min(len(blk_texts), int(tb) + 5)
                retrieved_ctx.append("".join(blk_texts[lo:hi]))
            ctx_lower = " ".join(retrieved_ctx).lower()
            ans_hit = int(
                inst["expected_answer"].lower() in ctx_lower
                or (len(expected_kw) > 0 and sum(1 for w in expected_kw if w in ctx_lower) / len(expected_kw) >= 0.7)
            )

            summary[name]["r1"] += hit1
            summary[name]["r3"] += hit3
            summary[name]["r5"] += hit5
            summary[name]["r10"] += hit10
            summary[name]["ans_in_top5"] += ans_hit
            extra = f" | buckets={st['total_buckets_per_layer']} ({st['index_kib_10L_fp8']:.0f} KiB FP8)" if st else ""
            print(f"  {name:<28} R@1={hit1} R@3={hit3} R@5={hit5} AnsSpan={ans_hit} ({elapsed_ms:.0f}ms){extra}")

    n = len(meta)
    print("\n" + "=" * 88)
    print(f"SUMMARY OVER {n} LONGMEMEVAL INSTANCES (strict per-user namespace isolation verified)")
    print("=" * 88)
    for name, _, _ in configs:
        s = summary[name]
        avg_ms = sum(s["ms"]) / max(1, len(s["ms"]))
        print(
            f"{name:<28} | R@1={s['r1']}/{n} ({s['r1']*100/n:5.1f}%) "
            f"| R@3={s['r3']}/{n} ({s['r3']*100/n:5.1f}%) "
            f"| R@5={s['r5']}/{n} ({s['r5']*100/n:5.1f}%) "
            f"| R@10={s['r10']}/{n} ({s['r10']*100/n:5.1f}%) "
            f"| AnsSpan={s['ans_in_top5']}/{n} ({s['ans_in_top5']*100/n:5.1f}%) "
            f"| {avg_ms:.0f}ms"
        )


def main():
    import tempfile
    tmp_base = Path(tempfile.gettempdir())
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument(
        "--data",
        default=os.environ.get(
            "LME_DATA",
            str(Path.home() / "LongMemEval" / "data" / "longmemeval_s_cleaned.json"),
        ),
    )
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--jsonl", default=str(tmp_base / "lme10_input.jsonl"))
    ap.add_argument("--meta", default=str(tmp_base / "lme10_meta.json"))
    ap.add_argument("--dump-dir", default=str(tmp_base / "lme10_dump"))
    args = ap.parse_args()

    if args.prepare:
        prepare_dataset(args.data, args.limit, args.jsonl, args.meta)
    if args.eval:
        eval_dumped(args.dump_dir, args.meta)
    if not args.prepare and not args.eval:
        ap.print_help()


if __name__ == "__main__":
    main()
