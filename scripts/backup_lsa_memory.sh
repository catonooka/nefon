#!/usr/bin/env bash
set -euo pipefail

# Generic, parameterized backup script for PHOTON-LSA L3 memory bank.
# Usage: backup_lsa_memory.sh [memory_dir] [backup_dir] [keep_count]

MEM_DIR="${1:-$HOME/.hermes/lsa-memory}"
BACKUP_DIR="${2:-$HOME/.hermes/backups/lsa-memory}"
KEEP="${3:-14}"

if [[ ! -d "$MEM_DIR" ]]; then
  echo "[lsa-backup] Memory dir not found: $MEM_DIR" >&2
  exit 1
fi

mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$BACKUP_DIR/lsa-memory-${TS}.tar.gz"
tar -czf "$OUT" -C "$(dirname "$MEM_DIR")" "$(basename "$MEM_DIR")"
chmod 600 "$OUT"

# Keep only the newest $KEEP archives
ls -1t "$BACKUP_DIR"/lsa-memory-*.tar.gz 2>/dev/null | tail -n +"$((KEEP + 1))" | xargs -r rm -f
echo "[lsa-backup] Saved $OUT ($(du -h "$OUT" | cut -f1))"
