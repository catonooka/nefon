#!/usr/bin/env python3
"""
Parameterized multi-profile installer for `nefon_context` (`NefonContextEngine`) + guardrail tuning.

- Zero hardcoded usernames or profile names: discovers `<hermes-home>` + `<hermes-home>/profiles/*`.
- Symlinks `nefon_context` into each profile's `plugins/` directory.
- Safely updates each profile's `config.yaml` (`yaml.safe_load` -> modify -> round-trip check ->
  timestamped `.bak` backup -> atomic `os.replace` with `0o600` permissions):
    * `context.engine: nefon_context`
    * `tool_loop_guardrails.hard_stop_after.identical_call_streak: 5`
    * `auxiliary.compression`: fast cloud `nous` / `google/gemini-3.7-flash` so summary generation
      never stalls on the local GPU or hits `finish_reason=length`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path
from typing import Any

import yaml


def _discover_homes(root_home: Path) -> list[Path]:
    homes = [root_home]
    profiles_dir = root_home / "profiles"
    if profiles_dir.is_dir():
        for child in sorted(profiles_dir.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                homes.append(child)
    return homes


def _link_plugin(home: Path, plugin_src: Path) -> None:
    pdir = home / "plugins"
    pdir.mkdir(parents=True, exist_ok=True)
    dst = pdir / "nefon_context"
    if dst.is_symlink():
        if dst.resolve() == plugin_src:
            return
        dst.unlink()
    elif dst.exists():
        raise RuntimeError(f"Refusing to overwrite non-symlink path: {dst}")
    dst.symlink_to(plugin_src)


def _update_config_yaml(
    cfg_path: Path,
    *,
    engine_name: str,
    identical_halt_after: int,
    aux_provider: str,
    aux_model: str,
) -> bool:
    if not cfg_path.is_file():
        return False
    raw_text = cfg_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        data = {}

    # 1. Activate model-aware `nefon_context` engine
    ctx_sec: dict[str, Any] = data.get("context") if isinstance(data.get("context"), dict) else {}
    ctx_sec["engine"] = engine_name
    data["context"] = ctx_sec

    # 2. Configure hard circuit-breaker backstop for identical tool-call streaks
    tlg: dict[str, Any] = (
        data.get("tool_loop_guardrails") if isinstance(data.get("tool_loop_guardrails"), dict) else {}
    )
    hsa: dict[str, Any] = tlg.get("hard_stop_after") if isinstance(tlg.get("hard_stop_after"), dict) else {}
    hsa["identical_call_streak"] = int(identical_halt_after)
    tlg["hard_stop_after"] = hsa
    data["tool_loop_guardrails"] = tlg

    # 3. Route auxiliary compression summarizer to fast cloud model so compaction never stalls local GPU
    if aux_provider and aux_model:
        aux: dict[str, Any] = data.get("auxiliary") if isinstance(data.get("auxiliary"), dict) else {}
        comp_aux: dict[str, Any] = aux.get("compression") if isinstance(aux.get("compression"), dict) else {}
        comp_aux["provider"] = aux_provider
        comp_aux["model"] = aux_model
        aux["compression"] = comp_aux
        data["auxiliary"] = aux

    rendered = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False)
    # Verify round-trip parse before touching disk
    reparsed = yaml.safe_load(rendered)
    assert isinstance(reparsed, dict) and reparsed.get("context", {}).get("engine") == engine_name

    ts = time.strftime("%Y%m%d_%H%M%S")
    bak_path = cfg_path.with_name(f"{cfg_path.name}.bak.{ts}")
    shutil.copy2(cfg_path, bak_path)
    os.chmod(bak_path, 0o600)

    tmp_path = cfg_path.with_name(f"{cfg_path.name}.tmp.{os.getpid()}")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(rendered)
    os.replace(tmp_path, cfg_path)
    os.chmod(cfg_path, 0o600)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Install and wire `nefon_context` across all Hermes profiles.")
    ap.add_argument("--hermes-home", default=os.path.expanduser("~/.hermes"))
    ap.add_argument(
        "--plugin-src",
        default=str(Path(__file__).resolve().parent.parent / "hermes-plugin" / "nefon_context"),
    )
    ap.add_argument("--engine-name", default="nefon_context")
    ap.add_argument("--identical-halt-after", type=int, default=5)
    ap.add_argument("--aux-provider", default="nous")
    ap.add_argument("--aux-model", default="google/gemini-3.7-flash")
    args = ap.parse_args()

    root_home = Path(args.hermes_home).expanduser().resolve()
    plugin_src = Path(args.plugin_src).expanduser().resolve()
    if not (plugin_src / "__init__.py").is_file():
        raise SystemExit(f"Plugin source missing __init__.py: {plugin_src}")

    homes = _discover_homes(root_home)
    for home in homes:
        _link_plugin(home, plugin_src)
        updated = _update_config_yaml(
            home / "config.yaml",
            engine_name=args.engine_name,
            identical_halt_after=args.identical_halt_after,
            aux_provider=args.aux_provider,
            aux_model=args.aux_model,
        )
        print(f"[ok] profile_home={home} | symlink=ok | config_updated={updated}")


if __name__ == "__main__":
    main()
