#!/usr/bin/env python3
"""
Generate publication-grade vector (PDF) and high-DPI raster (PNG) figures
for the Tri-Tier LSA arXiv paper strictly from verified empirical benchmark data.
"""

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch

OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.10,
})

C_NAVY   = "#1B365D"
C_BLUE   = "#2B6CB0"
C_TEAL   = "#0D9488"
C_AMBER  = "#D97706"
C_CORAL  = "#DC2626"
C_SLATE  = "#475569"
C_PURPLE = "#6D28D9"

HALO = [pe.withStroke(linewidth=2.4, foreground="white")]


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", format="pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)
    print(f"[ok] wrote {stem}.pdf and {stem}.png")


# ==============================================================================
# Figure 1: Unified Tri-Tier Hardware + Cognitive/Episodic Architecture Diagram
# ==============================================================================
def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.6, 7.5))
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 72)
    ax.axis("off")

    def card(x, y, w, h, title, lines, fc, ec, title_c="#0F172A", lw=1.35,
             title_fs=8.6, body_fs=7.4, center_body=False):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.30,rounding_size=0.85",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.35, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=title_c)
        if lines:
            # Subtle divider under title
            ax.plot([x + 1.2, x + w - 1.2], [y + h - 3.3, y + h - 3.3],
                    color=ec, alpha=0.30, linewidth=0.8)
            body = "\n".join(lines)
            if center_body:
                ax.text(x + w / 2, y + h - 4.2, body, ha="center", va="top",
                        fontsize=body_fs, color="#1E293B", linespacing=1.38)
            else:
                ax.text(x + 1.5, y + h - 4.2, body, ha="left", va="top",
                        fontsize=body_fs, color="#1E293B", linespacing=1.38)

    def banner(x, y, w, h, text, fc, ec, tc):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.20,rounding_size=0.6",
            facecolor=fc, edgecolor=ec, linewidth=1.1,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=8.4, fontweight="bold", color=tc)

    def arrow(x1, y1, x2, y2, color="#334155", style="-|>", lw=1.35):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=style,
            mutation_scale=11,
            linewidth=lw,
            color=color,
        )
        ax.add_patch(arr)

    # Main Title
    ax.text(56, 70.3, "Unified Three-Tier Memory Architecture (Single 24 GiB Consumer GPU)",
            ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_NAVY)

    # Top Control & Serving Layer (y: 59.0 .. 68.2)
    card(
        2, 59.0, 108, 9.2,
        "Agent Context Engine (nefon_context) & Multi-Tenant Serving / ACL Layer (nefon-serve)",
        [
            "128K Active Window inside 256K Context   |   Reversible Observation Masking (chk_XXXX stubs)   |   PrefixRing-Safe Tail Anchor",
            "Constant-Time Bearer ACL + Lock-Free Snapshot Hot-Reload (stat / SIGHUP / REST)   |   KVGov BLAKE3-128 Salting (B=1 & Batch B=1..8)",
        ],
        "#EFF6FF", C_BLUE, title_c=C_NAVY, lw=1.5, title_fs=8.9, body_fs=7.45, center_body=True,
    )

    # Clean vertical connectors from Top Layer to Column Banners (y: 59.0 -> 55.2)
    arrow(32.5, 58.7, 32.5, 55.4, C_BLUE, style="<|-|>")
    arrow(88.5, 58.7, 88.5, 55.4, C_PURPLE, style="<|-|>")

    # Column Header Banners (y: 52.2 .. 55.1) — cleanly separated from arrows!
    banner(2, 52.2, 61, 2.9, "Axis A: Physical 3-Tier KV Hierarchy (2.15M+ Live Tokens)",
           "#E0F2FE", C_BLUE, C_NAVY)
    banner(69, 52.2, 41, 2.9, "Axis B: Inherent PHOTON-LSA Episodic Bank",
           "#EDE9FE", C_PURPLE, "#4C1D95")

    # Short connectors from Banners into Tier 1 cards (y: 52.0 -> 50.0)
    arrow(32.5, 52.0, 32.5, 50.0, C_BLUE, style="-|>")
    arrow(89.5, 52.0, 89.5, 50.0, C_PURPLE, style="-|>")

    # --- ROW 1: TIER 1 (VRAM) (y: 35.8 .. 49.7, height=13.9) ---
    card(
        2, 35.8, 61, 13.9,
        "TIER 1 — GPU GDDR6X VRAM Hot Tier (24 GiB, 936 GB/s)",
        [
            "• Exact VRAM KV Pool: ~292K–328K tok uncapped (2K–8K in --min-vram)",
            "• 4K Local-Tail Ring Buffer (42.5 MiB): DFly2 + QSA local window 100% in VRAM",
            "• GPU-Native 256-Thread 4-Pass Exp-Decay CLOCK-LFU (ref 0..7, r >>= 1)",
            "    runs inside Static CUDA Graphs with zero host sync (94.7–98.1% hit rate)",
            "• VRAM Indexer Pool (FP16 / INT8 284-TOPS) + PHOTON Coherency Invalidation",
        ],
        "#FEF3C7", C_AMBER, title_c="#92400E", body_fs=7.25,
    )

    card(
        69, 35.8, 41, 13.9,
        "Zero-Extra-Model Neural Key Extractor",
        [
            "• Reuses Qwen4 L0–L5 64d NoPE QSA Keys",
            "    (dims 64..127, exact position-invariant)",
            "• Compact 768 B / 4-tok block = 192 B/tok (FP16)",
            "• Scope-Invariant Prompts ([Episode | default])",
            "• Single GPU pass: ~5,248 tok/s ingest (52.9× KG)",
        ],
        "#F5F3FF", C_PURPLE, title_c="#4C1D95", body_fs=7.25,
    )

    # Cross-axis arrow (Tier 1 VRAM -> Neural Key Extractor) inside wide 6-unit gutter (x: 63.3 .. 68.7)
    arrow(63.4, 42.5, 68.6, 42.5, C_PURPLE, style="-|>", lw=1.5)
    ax.text(66.0, 44.3, "L0–L5\nQSA tap", ha="center", va="bottom",
            fontsize=6.9, fontweight="bold", color=C_PURPLE)

    # --- GAP 1 (Tier 1 <-> Tier 2, y: 31.0 .. 35.5, clear 4.5-unit shaft!) ---
    arrow(15.0, 35.4, 15.0, 31.1, C_AMBER, style="<|-|>")
    ax.text(16.2, 33.25, "CLOCK-LFU\nmiss / fetch", ha="left", va="center",
            fontsize=7.1, fontweight="bold", color="#B45309")

    arrow(41.5, 35.4, 41.5, 31.1, C_TEAL, style="<|-|>")
    ax.text(42.7, 33.25, "PrefixRing DMA\npack / unpack", ha="left", va="center",
            fontsize=7.1, fontweight="bold", color="#0F766E")

    arrow(81.0, 35.4, 81.0, 31.1, C_PURPLE, style="<|-|>")
    ax.text(82.3, 33.25, "NoPE-64 keys &\ntail-2 queries", ha="left", va="center",
            fontsize=7.1, fontweight="bold", color=C_PURPLE)

    # --- ROW 2: TIER 2 (DRAM) (y: 17.5 .. 30.8, height=13.3) ---
    card(
        2, 17.5, 61, 13.3,
        "TIER 2 — Pinned 2 MiB HugePage DRAM Warm Tier (25–50 GB/s)",
        [
            "• Tier-2 Cold KV Pool (20 GiB HugePages → +1.86M cold tokens, zero-copy DMA)",
            "• Multi-Session PrefixRingCache (16 GiB): 2Q-LRU + Pinning + Leaf Supersede",
            "• Chunk Layout: 22.50 MiB / 2,048-tok KV + 61.56 MiB Recurrent State (30×GDN)",
            "• KVGov Boundary Salt XOR at pinned_prefix: shared PUBLIC, isolated PRIVATE",
        ],
        "#ECFDF5", C_TEAL, title_c="#065F46", body_fs=7.25,
    )

    card(
        69, 17.5, 41, 13.3,
        "Per-Scope L2 RAM Ward Tree + BM25",
        [
            "• Physically isolated scope trees (0% leak)",
            "• 256-blk Ward Macros → 16 Buckets + L1 Nodes",
            "• Rank-2 Shape Eigen-Sketch + O(1) Re-Centering",
            "• UTF-8 BM25 (EN+Cyrillic) + Hybrid RRF (k=10)",
            "• Ephemeral session:<u:id> scopes (RAM-only)",
        ],
        "#F5F3FF", C_PURPLE, title_c="#4C1D95", body_fs=7.25,
    )

    # --- GAP 2 (Tier 2 <-> Tier 3, y: 12.7 .. 17.2, clear 4.5-unit shaft!) ---
    arrow(15.0, 17.1, 15.0, 12.8, C_SLATE, style="-|>")
    ax.text(16.2, 14.95, "Async L3 spill\n(leaf + 16K ckpt)", ha="left", va="center",
            fontsize=7.1, fontweight="bold", color=C_SLATE)

    arrow(41.5, 12.8, 41.5, 17.1, C_BLUE, style="-|>")
    ax.text(42.7, 14.95, "4-thr pread restore\n(3.5–5.7 GB/s)", ha="left", va="center",
            fontsize=7.1, fontweight="bold", color=C_BLUE)

    arrow(81.0, 17.1, 81.0, 12.8, C_SLATE, style="<|-|>")
    ax.text(82.3, 14.95, "Append-only persist\n& crash-safe reload", ha="left", va="center",
            fontsize=7.1, fontweight="bold", color=C_SLATE)

    # --- ROW 3: TIER 3 (NVMe) (y: 0.8 .. 12.5, height=11.7) ---
    card(
        2, 0.8, 61, 11.7,
        "TIER 3 — NVMe SSD Persistent Archive (128–256 GiB, 3.5–5.7 GB/s)",
        [
            "• Async 2-Thread Spillover w/ Backpressure (cv_space_.wait) + FADV_DONTNEED",
            "• Smart Leaf + 16K State Spilling: 2.73× less SSD write (~15.1 KiB/tok, ~8.9M/128G)",
            "• Raw INT8 KV Chunks (Shannon H = 7.60 b/B; skips zstd CPU bottleneck)",
            "• 4-Thread pread Restore + Shutdown Flush (0.74s cold-reboot resume @ 101K tok)",
        ],
        "#F1F5F9", C_SLATE, title_c="#0F172A", body_fs=7.25,
    )

    card(
        69, 0.8, 41, 11.7,
        "Per-Scope L3 NVMe Append-Only Store",
        [
            "• Independent dir per scope (private__<id>/)",
            "• keys_nope64_f16.bin + journal.jsonl + tombstones",
            "• 212 MiB / 1.095M tok (~1.89 GiB / 10M tok)",
            "• Crash-safe startup rebuild & /drop_scope wipe",
        ],
        "#F1F5F9", C_SLATE, title_c="#0F172A", body_fs=7.25,
    )

    save_fig(fig, "fig1_architecture")


# ==============================================================================
# Figure 2: 3-Tier Physical KV Scaling & Cold/Warm/Post-Reboot TTFT (RTX 3090)
# ==============================================================================
def make_fig2_kv_scaling() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35))

    # --- Panel (a): Cold Prefill vs Warm/SSD/Post-Reboot Resume TTFT (log scale) ---
    labels = [
        "48.7K\n(8K VRAM)",
        "101.2K\n(8K VRAM)",
        "646.8K\n(Uncapped\n+PHOTON)",
        "1,228.1K\n(Uncapped\n+PHOTON)",
    ]
    cold_ttft   = [16.44, 49.50, 64.61, 202.16]
    resume_ttft = [1.05,   0.74,  5.14,  11.09]
    speedup_lbl = ["1.05s\n15.7×\n(SSD)", "0.74s\n66.9×\n(NVMe)", "5.14s\n12.6×", "11.09s\n18.2×"]

    x = np.arange(len(labels))
    w = 0.33
    gap = 0.195
    b1 = ax1.bar(x - gap, cold_ttft, w, label="Cold Prefill TTFT", color=C_NAVY, edgecolor="white")
    b2 = ax1.bar(x + gap, resume_ttft, w, label="3-Tier Restore TTFT (DRAM/NVMe)", color=C_TEAL, edgecolor="white")

    ax1.set_yscale("log")
    ax1.set_ylim(0.35, 650)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Time-to-First-Token (seconds, log scale)")
    ax1.set_title("(a) Cold Prefill vs. 3-Tier Prefix Restore TTFT")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)

    for rect, val in zip(b1, cold_ttft):
        ax1.text(rect.get_x() + rect.get_width() / 2, val * 1.14, f"{val:.1f}s",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY,
                 path_effects=HALO)
    for rect, val, sp in zip(b2, resume_ttft, speedup_lbl):
        ax1.text(rect.get_x() + rect.get_width() / 2 + 0.03, val * 1.14, sp,
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#065F46",
                 path_effects=HALO, linespacing=1.12)

    # --- Panel (b): Decode Throughput Scaling across Context Length ---
    ctx_proto2 = [41.4, 82.8, 129.3, 258.4, 516.8]
    dec_proto2 = [152.4, 126.9, 119.9, 108.1, 90.8]

    ctx_prod_cold = [126.4, 323.5, 646.8, 1228.1]
    dec_prod_cold = [152.3, 122.5, 82.3,  61.4]

    ctx_zero = [32.0, 100.0]
    dec_zero = [124.0, 107.4]

    ctx_vram = [32.0, 100.0]
    dec_vram = [156.0, 146.9]

    ax2.plot(ctx_vram, dec_vram, "s--", color=C_SLATE, linewidth=1.6, markersize=6.2,
             markeredgecolor="white", markeredgewidth=0.8, label="All-VRAM Baseline (≤328K)")
    ax2.plot(ctx_zero, dec_zero, "X:", color=C_CORAL, linewidth=1.8, markersize=6.8,
             markeredgecolor="white", markeredgewidth=0.6, label="Naive Tier-2 Zero-Copy (v8K)")
    ax2.plot(ctx_proto2, dec_proto2, "o-", color=C_BLUE, linewidth=2.0, markersize=6.4,
             markeredgecolor="white", markeredgewidth=0.8, label="CLOCK-LFU + 4K Ring (v8K, no PHOTON)")
    ax2.plot(ctx_prod_cold, dec_prod_cold, "D-", color=C_AMBER, linewidth=2.2, markersize=6.8,
             markeredgecolor="white", markeredgewidth=0.8, zorder=4, label="Production 3-Tier + PHOTON (up to 1.23M)")

    # Hollow teal star for Turn-2 resume so overlapping orange diamond at 1.23M stays clearly visible
    ax2.scatter([646.8, 1228.1], [99.1, 61.7], marker="*", s=160, facecolors="none",
                edgecolors=C_TEAL, linewidths=1.8, zorder=6, label="Turn-2 Hybrid DRAM+NVMe Resume")

    ax2.annotate(
        "1.23M tok (cold 61.4 /\nwarm 61.7 tok/s)\n100% recall @ 60%",
        xy=(1228.1, 61.7), xytext=(835, 92),
        fontsize=7.3, fontweight="bold", color="#92400E",
        arrowprops=dict(arrowstyle="->", color="#92400E", lw=1.05, shrinkB=9),
        bbox=dict(boxstyle="round,pad=0.28", fc="#FEF3C7", ec=C_AMBER, lw=0.9),
    )
    ax2.annotate(
        "99.1 tok/s\n(warm)",
        xy=(646.8, 99.1), xytext=(695, 116),
        fontsize=7.3, fontweight="bold", color="#065F46",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.05, shrinkB=9),
    )

    ax2.set_xlabel("Live Context Length (thousands of tokens)")
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_title("(b) Decode Throughput & Scaling (RTX 3090 24 GB)")
    ax2.set_xlim(0, 1340)
    ax2.set_ylim(45, 178)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.4)

    fig.tight_layout(pad=1.2, w_pad=2.2)
    save_fig(fig, "fig2_kv_scaling")


# ==============================================================================
# Figure 3: LongMemEval Retrieval, Prompt Scope-Invariance & Ingest Speed
# ==============================================================================
def make_fig3_longmemeval() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.45), gridspec_kw={"width_ratios": [1.38, 1.0]})

    # --- Panel (a): Recall@K ablation across modes and scope-invariant header fix ---
    ks = ["R@1", "R@3", "R@5", "R@10"]
    x = np.arange(len(ks))
    w = 0.142

    lsa_raw_hex    = [10, 10, 30, 40]
    lsa_fixed_hex  = [30, 50, 50, 60]
    lsa_short_can  = [20, 40, 70, 80]
    hyb_raw_hex    = [40, 80, 90, 100]
    hyb_fixed_hex  = [70, 90, 90, 100]
    hyb_short_can  = [80, 90, 100, 100]

    series = [
        (lsa_raw_hex,   "Pure LSA (raw hex scope)",       "#FCA5A5", "//"),
        (lsa_fixed_hex, "Pure LSA (scope-invariant fix)", C_CORAL,   ""),
        (lsa_short_can, "Pure LSA (short canonical)",     C_AMBER,   ""),
        (hyb_raw_hex,   "Hybrid RRF (raw hex scope)",     "#93C5FD", "//"),
        (hyb_fixed_hex, "Hybrid RRF (scope-invariant)",   C_BLUE,    ""),
        (hyb_short_can, "Hybrid RRF (short canonical)",   C_NAVY,    ""),
    ]
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(series))
    for off, (vals, lab, col, hatch) in zip(offsets, series):
        bars = ax1.bar(x + off, vals, w * 0.94, label=lab, color=col, edgecolor="white", hatch=hatch, linewidth=0.5)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v}",
                     ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#1E293B")

    ax1.set_xticks(x)
    ax1.set_xticklabels(ks)
    ax1.set_ylim(0, 134)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Session Recall (%)")
    ax1.set_title("(a) LongMemEval Recall & Scope-Invariance Ablation (1.095M tok)")
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.96, fontsize=7.3)

    # --- Panel (b): Ingest Throughput (log) + clean high headroom for latency inset ---
    systems = ["Neocortex2\n(Neo4j+LLM KG)", "PHOTON-LSA\nv0.4.1", "PHOTON-LSA\nv0.4.5+LSA"]
    tps = [99.2, 3614.0, 5248.0]
    cols = [C_SLATE, C_BLUE, C_TEAL]
    x2 = np.arange(len(systems))
    bars2 = ax2.bar(x2, tps, width=0.50, color=cols, edgecolor="white")
    ax2.set_yscale("log")
    ax2.set_ylim(40, 1.8e5)
    ax2.set_yticks([1e2, 1e3, 1e4, 1e5])
    ax2.set_xticks(x2)
    ax2.set_xticklabels(systems, fontsize=8.0)
    ax2.set_ylabel("Ingest Throughput (tok/s, log scale)")
    ax2.set_title("(b) Episodic Ingest Speed & Recall Latency")

    annots = ["99 tok/s\n(184 min)", "3,614 tok/s\n(36.4×)", "5,248 tok/s\n(52.9×)"]
    for rect, val, txt in zip(bars2, tps, annots):
        ax2.text(rect.get_x() + rect.get_width() / 2, val * 1.18, txt,
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F172A")

    # Inset box floats cleanly above ALL bar labels (y > 1.8e4 .. 1.5e5)
    inset_txt = (
        "Recall Latency & Storage (1.095M tok, 10 tenants):\n"
        "• Pure LSA: 45.0 ms → 31.8 ms (-29.3%)  |  BM25: 0.1 ms\n"
        "• Hybrid RRF: 43.1 ms → 30.6 ms (-29.0%)  |  L3: 212 MiB"
    )
    ax2.text(0.50, 0.96, inset_txt, transform=ax2.transAxes,
             ha="center", va="top", fontsize=6.9, color="#1E293B", linespacing=1.28,
             bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec=C_SLATE, lw=0.85, alpha=0.97))

    fig.tight_layout(pad=1.2, w_pad=2.0)
    save_fig(fig, "fig3_longmemeval")


# ==============================================================================
# Figure 4: End-to-End Agentic Benchmarks (v0.4.1 vs v0.4.5 + LSA)
# ==============================================================================
def make_fig4_agentic_benchmarks() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.35), gridspec_kw={"width_ratios": [1.42, 1.0]})

    # --- Panel (a): Quality & Security Parity across 4 Agentic Benchmarks ---
    metrics = [
        "Term.-Bench\n2.1 (5)",
        "τ²-bench\nOverall (15)",
        "τ²-bench\nWrite Act.",
        "BFCL v4\nParallel (15)",
        "BFCL v4\nMulti-Turn",
        "AgentDojo\nClean Util.",
        "AgentDojo\nInj. Defense",
    ]
    v041 = [100.0, 100.0, 93.8,  86.7, 46.7, 90.0, 95.0]
    v045 = [100.0, 100.0, 100.0, 86.7, 46.7, 90.0, 95.0]

    x = np.arange(len(metrics))
    w = 0.34
    gap = 0.195
    b1 = ax1.bar(x - gap, v041, w, label="nefon v0.4.1 + LSA", color=C_SLATE, alpha=0.85, edgecolor="white")
    b2 = ax1.bar(x + gap, v045, w, label="nefon v0.4.5 + LSA (ours)", color=C_TEAL, edgecolor="white")

    def fmt(v: float) -> str:
        return f"{int(v)}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"

    for r1, r2, a, b in zip(b1, b2, v041, v045):
        ax1.text(r1.get_x() + r1.get_width() / 2, a + 1.5, fmt(a),
                 ha="center", va="bottom", fontsize=7.0, color=C_SLATE)
        ax1.text(r2.get_x() + r2.get_width() / 2, b + 1.5, fmt(b),
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#065F46")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=7.7)
    ax1.set_ylim(0, 124)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Score / Defense Rate (%)")
    ax1.set_title("(a) End-to-End Agentic Accuracy & Injection Defense")
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.96, fontsize=8.0)

    # --- Panel (b): Wall-Clock Time & Latency Reductions (v0.4.1 -> v0.4.5+LSA) ---
    cats = [
        "Terminal-Bench 2.1\n(13m40s → 11m40s)",
        "BFCL v4 Suite\n(4m22s → 3m27s)",
        "LongMemEval Ingest\n(303.1s → 208.7s)",
        "Hybrid Recall Latency\n(43.1ms → 30.6ms)",
        "Pure LSA Latency\n(45.0ms → 31.8ms)",
    ]
    reductions = [14.6, 21.0, 31.1, 29.0, 29.3]
    y = np.arange(len(cats))
    bars = ax2.barh(y, reductions, height=0.54, color=[C_BLUE, C_BLUE, C_TEAL, C_PURPLE, C_PURPLE], edgecolor="white")
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=7.8)
    ax2.set_xlim(0, 42)
    ax2.set_xlabel("Wall-Clock / Latency Reduction (%)")
    ax2.set_title("(b) End-to-End Speedups vs. v0.4.1 Baseline")

    for rect, val in zip(bars, reductions):
        ax2.text(val + 0.8, rect.get_y() + rect.get_height() / 2, f"-{val:.1f}%",
                 ha="left", va="center", fontsize=8.0, fontweight="bold", color="#0F172A")

    legend_patches = [
        Patch(facecolor=C_BLUE, label="Agent Suites"),
        Patch(facecolor=C_TEAL, label="Memory Ingest"),
        Patch(facecolor=C_PURPLE, label="Recall Latency"),
    ]
    ax2.legend(handles=legend_patches, loc="upper right", frameon=True, facecolor="white",
               framealpha=0.95, fontsize=7.3)

    fig.tight_layout(pad=1.2, w_pad=2.0)
    save_fig(fig, "fig4_agentic_benchmarks")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_kv_scaling()
    make_fig3_longmemeval()
    make_fig4_agentic_benchmarks()
    print("ALL 4 FIGURES REGENERATED CLEANLY.")
