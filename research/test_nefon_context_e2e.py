#!/usr/bin/env python3
"""
End-to-end verification suite for `nefon_context` (`NefonContextEngine`) + `tool_guardrails` halt backstop
+ live A/B loop-breaking & reversible recall on `qwen4-35b-a3b` (`http://127.0.0.1:8082/v1`).

Uses a temporary `HERMES_HOME` and an isolated benchmark Bearer token (`sk-test-nefon-ctx`) so
zero user profiles or permanent `private:*` memories are ever touched.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

HERMES_ROOT = os.environ.get("HERMES_ROOT", str(Path.home() / ".hermes" / "hermes-agent"))
if HERMES_ROOT not in sys.path:
    sys.path.insert(0, HERMES_ROOT)

from agent.context_engine import ContextEngine
from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController


def _load_plugin_module(plugin_dir: Path):
    pkg_name = "_hermes_test_nefon_context"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        plugin_dir / "__init__.py",
        submodule_search_locations=[str(plugin_dir)],
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _chat_completion(messages: list[dict], tools: list[dict]) -> dict:
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "tools": tools,
        "temperature": 0.0,
        "max_tokens": 512,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8082/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer sk-test-nefon-ctx",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    tmp_home = Path(tempfile.mkdtemp(prefix="nefon_ctx_test_"))
    try:
        plugin_dir = Path(__file__).resolve().parent.parent / "hermes-plugin" / "nefon_context"
        mod = _load_plugin_module(plugin_dir)
        NefonContextEngine = mod.NefonContextEngine

        # 1. ABC Contract + clone_for_agent() + Model-Aware Budget Switching
        eng = NefonContextEngine(hermes_home=str(tmp_home))
        assert isinstance(eng, ContextEngine)
        assert eng.name == "nefon_context"

        clone = eng.clone_for_agent()
        assert isinstance(clone, NefonContextEngine) and clone is not eng

        clone.update_model("qwen4-35b-a3b", 400_640, base_url="http://127.0.0.1:8082/v1", provider="custom")
        assert clone.context_length == 400_640, "context_length must stay >=64K for Hermes floor check"
        assert clone.threshold_tokens == 45_056, f"expected 45056 sweet-spot cap, got {clone.threshold_tokens}"
        assert clone.protect_last_n == 8

        # Switch to cloud Gemini -> must restore cloud budget and pass-through select_context
        clone.update_model("google/gemini-4-carbon", 1_000_000, base_url="https://inference-api.nousresearch.com/v1", provider="nous")
        assert clone.threshold_tokens >= 200_000, f"cloud model threshold unexpectedly capped: {clone.threshold_tokens}"
        assert clone.select_context([{"role": "user", "content": "hi"}]) is None

        # Switch back to local Qwen4
        clone.update_model("qwen4-35b-a3b", 400_640, base_url="http://127.0.0.1:8082/v1", provider="custom")
        clone.on_session_start("sess_e2e_001", hermes_home=str(tmp_home), model="qwen4-35b-a3b")
        print("[PASS 1/5] ContextEngine ABC, clone_for_agent, and model-aware budget switching")

        # 2. Lossless Reversible Observation Masking + `nefon_session_recall` (ID + Cyrillic/Code BM25)
        msgs: list[dict] = [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "Прогони диагностику всех сервисов и найди причину падения пайплайна."},
        ]
        secret_needle = "CRITICAL_ROOT_CAUSE_LINE_774: ZeroDivisionError in module alpha_telemetry_sync.py (код ошибки СЕРВЕР-404)"
        for idx in range(8):
            call_id = f"call_{idx:03d}"
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "terminal", "arguments": json.dumps({"command": f"check_step_{idx}.sh"})},
                }],
            })
            payload_body = (
                f"Header log for step {idx}\n"
                + (secret_needle + "\n" if idx == 0 else "")
                + ("INFO: routine health line ok\n" * 80)
                + f"Footer step {idx} done"
            )
            msgs.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": "terminal",
                "content": json.dumps({"output": payload_body, "exit_code": 0}, ensure_ascii=False),
            })
        # Start a new turn at the end
        turn_start_idx = len(msgs)
        msgs.append({"role": "user", "content": "Назови точную строку ошибки из самого первого лога."})

        pruned_msgs, n_folded = clone.prune_tool_results_only(msgs, current_tokens=28_000, turn_start=turn_start_idx)
        assert n_folded == 2, f"expected 2 oldest tool results folded (keeping 6 recent), got {n_folded}"
        assert "[nefon_context folded chk_0001" in pruned_msgs[3]["content"]
        assert secret_needle not in pruned_msgs[3]["content"], "folded stub should replace raw body"
        # Recent 6 tool outputs must remain untouched
        assert "Footer step 7 done" in pruned_msgs[-2]["content"]

        # Recover exact lossless body via `chunk_id` AND via Cyrillic+code query!
        by_id = json.loads(clone.handle_tool_call("nefon_session_recall", {"chunk_id": "chk_0001"}))
        assert secret_needle in by_id["content"], "exact lossless chunk recovery failed"

        by_query = json.loads(clone.handle_tool_call("nefon_session_recall", {"query": "ZeroDivisionError СЕРВЕР-404"}))
        assert by_query["results"] and by_query["results"][0]["chunk_id"] == "chk_0001"
        print("[PASS 2/5] Reversible Observation Masking + `nefon_session_recall` (exact ID + RU/EN BM25)")

        # 3. PrefixRing-Safe Loop-Tail Collapsing + 4K Local-Tail Ring Recitation
        loop_msgs: list[dict] = [
            {"role": "system", "content": "You are a concise assistant. Answer from available data."},
            {"role": "user", "content": "Проверь статус задачи в results.json и дай краткий ответ."},
        ]
        for step in range(5):
            cid = f"loop_call_{step}"
            loop_msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": cid,
                    "type": "function",
                    "function": {
                        "name": "execute_code",
                        "arguments": json.dumps({"code": "import json; print(json.load(open('results.json')).get('reward'))"}),
                    },
                }],
            })
            loop_msgs.append({
                "role": "tool",
                "tool_call_id": cid,
                "name": "execute_code",
                "content": json.dumps({
                    "output": "None\n",
                    "exit_code": 0,
                    "duration_seconds": 0.01 + step * 0.003,
                    "kernel": {"execution_count": 10 + step},
                }),
            })

        selected = clone.select_context(loop_msgs)
        assert selected is not None
        # Prefix (`system` + `user`) must be 100% untouched for PrefixRingCache!
        assert selected[0] == loop_msgs[0] and selected[1] == loop_msgs[1]
        # 5 identical rounds (10 tail msgs) -> collapsed to round #1 + round #5 (4 tail msgs)!
        assert len(selected) == 2 + 4, f"expected 6 messages after collapsing 3 middle loop rounds, got {len(selected)}"
        assert "NEFON CIRCUIT BREAKER" in selected[-1]["content"]
        assert "<nefon-tail-anchor>" in selected[-1]["content"]
        print("[PASS 3/5] PrefixRing-safe Loop-Tail Collapsing (5 identical rounds -> 2) + 4K Tail Anchor")

        # 4. Hard Backstop in `ToolCallGuardrailController` (`identical_call_streak: 5`)
        g_cfg = ToolCallGuardrailConfig.from_mapping({"hard_stop_after": {"identical_call_streak": 5}})
        assert g_cfg.identical_streak_halt_after == 5
        ctrl = ToolCallGuardrailController(config=g_cfg)
        same_args = {"code": "print(None)"}
        same_res = json.dumps({"output": "None\n", "exit_code": 0, "duration_seconds": 0.02, "kernel": {"execution_count": 1}})
        for i in range(1, 6):
            dec_pre = ctrl.before_call("execute_code", same_args)
            assert dec_pre.allows_execution, f"call {i} should execute"
            ctrl.after_call("execute_code", same_args, same_res)
            ctrl.observe_call("execute_code", same_args, same_res, failed=False, tool_call_id=f"c{i}")
        # 6th identical call MUST physically halt!
        dec_6 = ctrl.before_call("execute_code", same_args)
        assert dec_6.action == "halt" and dec_6.should_halt, f"expected hard halt on 6th repeat, got {dec_6}"
        print("[PASS 4/5] ToolCallGuardrailController hard halt backstop (`identical_call_streak: 5`)")

        # 5. Live GPU E2E against `qwen4-35b-a3b` on `127.0.0.1:8082`:
        #    Feed `selected` (collapsed loop + breaker + `nefon_session_recall` tool) to live Qwen4
        #    and verify it DOES NOT emit the identical `execute_code` call again!
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "execute_code",
                    "description": "Run Python code.",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                        "required": ["code"],
                    },
                },
            },
            {
                "type": "function",
                "function": clone.get_tool_schemas()[0],
            },
        ]
        resp = _chat_completion(selected, tools)
        choice_msg = resp["choices"][0]["message"]
        tcalls = choice_msg.get("tool_calls") or []
        repeated_same = False
        for tc in tcalls:
            fn = tc.get("function") or {}
            if fn.get("name") == "execute_code" and ".get('reward')" in str(fn.get("arguments", "")):
                repeated_same = True
        assert not repeated_same, f"Live Qwen4 still repeated identical execute_code call: {tcalls}"
        print(
            f"[PASS 5/5] Live GPU `qwen4-35b-a3b` E2E broke out of poisoned loop immediately! "
            f"(tool_calls={len(tcalls)}, reply_preview={str(choice_msg.get('content') or '')[:90]!r})"
        )

        # Clean session reset verification
        clone.on_session_reset()
        assert clone._ensure_store().chunk_count == 0
        print("ALL 5 E2E SUITES PASSED!")
    finally:
        shutil.rmtree(tmp_home, ignore_errors=True)


if __name__ == "__main__":
    main()
