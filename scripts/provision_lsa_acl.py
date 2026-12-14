#!/usr/bin/env python3
"""
Generic, parameterized ACL & per-profile provisioning CLI for PHOTON-LSA (`nefon-serve` + Hermes).

Zero hardcoded usernames or profile names! Discovers Hermes profiles dynamically from
`--hermes-home` (the default profile + any subdirs under `<hermes-home>/profiles/*`) OR
accepts explicit `--profile` definitions.

Examples:
  # Auto-discover all profiles under ~/.hermes, marking one profile as shared group scope:
  python3 provision_lsa_acl.py \
      --hermes-home ~/.hermes \
      --url http://127.0.0.1:8082 \
      --acl-out ~/.hermes/lsa_acl.json \
      --shared-profile <group_profile_name> \
      --link-plugin

  # Explicit profile definitions (format: id:home_dir:write_scope:read_scope1,read_scope2):
  python3 provision_lsa_acl.py \
      --url http://127.0.0.1:8082 \
      --acl-out /etc/nefon/lsa_acl.json \
      --profile alice:/srv/hermes/alice:private:alice:private:alice,shared:team \
      --profile bob:/srv/hermes/bob:private:bob:private:bob,shared:team
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
from pathlib import Path
from typing import Any


def _write_secure_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def _discover_profiles(
    hermes_home: Path,
    default_id: str,
    shared_profiles: set[str],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    shared_scopes = [f"shared:{name}" for name in sorted(shared_profiles)]

    # Default profile at hermes_home
    entries.append({
        "id": default_id,
        "home": hermes_home,
        "write_scope": f"private:{default_id}",
        "read_scopes": [f"private:{default_id}"] + shared_scopes,
    })

    profiles_root = hermes_home / "profiles"
    if profiles_root.is_dir():
        for child in sorted(profiles_root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            pid = child.name
            if pid in shared_profiles:
                w_scope = f"shared:{pid}"
                r_scopes = [w_scope]
            else:
                w_scope = f"private:{pid}"
                r_scopes = [w_scope] + shared_scopes
            entries.append({
                "id": pid,
                "home": child,
                "write_scope": w_scope,
                "read_scopes": r_scopes,
            })
    return entries


def main() -> None:
    ap = argparse.ArgumentParser(description="Provision PHOTON-LSA ACL and per-profile Hermes configs.")
    ap.add_argument("--hermes-home", default=os.path.expanduser("~/.hermes"))
    ap.add_argument("--default-id", default="default", help="Principal ID for the default Hermes profile")
    ap.add_argument(
        "--shared-profile",
        action="append",
        default=[],
        help="Profile name(s) acting as shared scopes (write_scope=shared:<name>, readable by all private profiles)",
    )
    ap.add_argument("--url", default="http://127.0.0.1:8082", help="nefon-serve base URL")
    ap.add_argument("--acl-out", required=True, help="Output path for nefon-serve --memory-acl JSON")
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "lsa", "bm25"])
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--keep-existing", action="store_true", help="Preserve existing tokens from --acl-out if present")
    ap.add_argument("--preserve-token-from", default="", help="Optional previous default principal ID whose token should be carried over to --default-id")
    ap.add_argument("--link-plugin", action="store_true", help="Symlink lsa_memory plugin into each discovered profile")
    ap.add_argument("--wire-hermes-config", action="store_true", help="Update each profile's config.yaml to use lsa_memory + per-profile Bearer api_key")
    ap.add_argument("--replace-provider", default="", help="Optional previous memory provider plugin name to remove from plugins.enabled")
    args = ap.parse_args()

    hermes_home = Path(args.hermes_home).expanduser().resolve()
    acl_path = Path(args.acl_out).expanduser().resolve()
    shared_set = set(args.shared_profile)

    existing_acl: dict[str, Any] = {}
    if args.keep_existing and acl_path.is_file():
        existing_acl = json.loads(acl_path.read_text(encoding="utf-8"))

    server_secret = existing_acl.get("server_secret") or secrets.token_hex(32)
    old_principals = existing_acl.get("principals") or {}

    discovered = _discover_profiles(hermes_home, args.default_id, shared_set)
    principals: dict[str, Any] = {}
    plugin_src = hermes_home / "plugins" / "lsa_memory"

    for ent in discovered:
        pid = ent["id"]
        old_tok = (old_principals.get(pid) or {}).get("token")
        if not old_tok and pid == args.default_id and args.preserve_token_from:
            old_tok = (old_principals.get(args.preserve_token_from) or {}).get("token")
        tok = old_tok if (args.keep_existing and old_tok) else f"lsa_{secrets.token_urlsafe(24)}"
        principals[pid] = {
            "token": tok,
            "write_scope": ent["write_scope"],
            "read_scopes": ent["read_scopes"],
        }

        prof_cfg = {
            "url": args.url.rstrip("/"),
            "token": tok,
            "mode": args.mode,
            "top_k": args.top_k,
            "auto_recall": True,
            "auto_retain": True,
            "use_photon": True,
        }
        _write_secure_json(ent["home"] / "lsa_memory.json", prof_cfg)

        if args.link_plugin and ent["home"] != hermes_home and plugin_src.is_dir():
            dst_plugins = ent["home"] / "plugins"
            dst_plugins.mkdir(parents=True, exist_ok=True)
            dst_link = dst_plugins / "lsa_memory"
            if dst_link.is_symlink() or not dst_link.exists():
                if dst_link.is_symlink():
                    dst_link.unlink()
                dst_link.symlink_to(plugin_src)

        if args.wire_hermes_config:
            cfg_file = ent["home"] / "config.yaml"
            if cfg_file.is_file():
                import shutil, yaml
                bak = ent["home"] / "config.yaml.bak-pre-lsa"
                if not bak.exists():
                    shutil.copy2(cfg_file, bak)
                ycfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
                mem = ycfg.get("memory")
                if not isinstance(mem, dict):
                    mem = {}
                    ycfg["memory"] = mem
                mem["provider"] = "lsa_memory"

                plug = ycfg.get("plugins")
                if not isinstance(plug, dict):
                    plug = {}
                    ycfg["plugins"] = plug
                enabled = list(plug.get("enabled") or [])
                if args.replace_provider and args.replace_provider in enabled:
                    enabled = [x for x in enabled if x != args.replace_provider]
                if "lsa_memory" not in enabled:
                    enabled.append("lsa_memory")
                plug["enabled"] = enabled

                target_base = args.url.rstrip("/")
                # Wire per-profile Bearer token into matching local nefon-serve URLs for KVGov Boundary Salting
                for cp in (ycfg.get("custom_providers") or []):
                    if isinstance(cp, dict) and str(cp.get("base_url") or "").rstrip("/").startswith(target_base):
                        cp["api_key"] = tok
                mdl = ycfg.get("model")
                if isinstance(mdl, dict) and str(mdl.get("base_url") or "").rstrip("/").startswith(target_base):
                    if "api_key" in mdl:
                        mdl["api_key"] = tok

                tmp_cfg = cfg_file.with_suffix(".yaml.tmp")
                tmp_cfg.write_text(yaml.safe_dump(ycfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
                os.replace(tmp_cfg, cfg_file)

        print(f"  [ok] profile={pid} write_scope={ent['write_scope']} read_scopes={ent['read_scopes']} token=[REDACTED]")

    _write_secure_json(acl_path, {"server_secret": server_secret, "principals": principals})
    print(f"Wrote ACL ({len(principals)} principals) to {acl_path} (chmod 600).")


if __name__ == "__main__":
    main()
