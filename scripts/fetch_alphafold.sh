#!/usr/bin/env bash
# Fetch AlphaFold DB structures for the accessions this project needs.
#
# LICENCE: AlphaFold DB is released by EMBL-EBI/DeepMind under CC-BY-4.0, and
# bulk programmatic download is explicitly permitted. Cite Jumper et al. 2021
# and Varadi et al. 2024. This script is polite about it: one file at a time,
# a real User-Agent, a pause between requests, and it never re-fetches a file
# it already has.
#
#   bash scripts/fetch_alphafold.sh
#   bash scripts/fetch_alphafold.sh --list data/external/alphafold_accessions.tsv \
#        --out data/external/alphafold --sleep 0.5
set -uo pipefail
cd "$(dirname "$0")/.."

LIST=data/external/alphafold_accessions.tsv
OUT=data/external/alphafold
SLEEP=0.5
VERSION=v6                  # fallback only; the API is asked for the current file
PYBIN="${PYBIN:-python3}"
AGENT="TP53-GBM-research/1.0 (academic; contact via repository)"
while [ $# -gt 0 ]; do
  case "$1" in
    --list)    LIST="$2"; shift 2 ;;
    --out)     OUT="$2";  shift 2 ;;
    --sleep)   SLEEP="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --python)  PYBIN="$2"; shift 2 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[ -s "$LIST" ] || { echo "accession list not found: $LIST" >&2; exit 2; }
mkdir -p "$OUT"

ok=0; skipped=0; failed=0
: > "$OUT/FAILED.txt"
while IFS=$'\t' read -r ACC GENE; do
  [ -z "${ACC:-}" ] && continue
  DEST="$OUT/AF-${ACC}-F1.pdb"
  if [ -s "$DEST" ]; then skipped=$((skipped+1)); continue; fi
  # Ask the API which file is current instead of hard-coding a model version.
  # AlphaFold DB bumps it (v4 -> v6 already), and a guessed version 404s.
  URL=$(curl -sSL --retry 3 --retry-delay 2 --max-time 60 \
        -A "$AGENT" "https://alphafold.ebi.ac.uk/api/prediction/${ACC}" \
        | "$PYBIN" -c "import json,sys
try:
    print(json.load(sys.stdin)[0]['pdbUrl'])
except Exception:
    pass" 2>/dev/null)
  if [ -z "$URL" ]; then
    URL="https://alphafold.ebi.ac.uk/files/AF-${ACC}-F1-model_${VERSION}.pdb"
  fi
  # --fail so a 404 does not leave an HTML error page pretending to be a PDB.
  if curl -sSfL --retry 3 --retry-delay 2 --max-time 120 \
       -A "$AGENT" -o "$DEST.part" "$URL"; then
    mv "$DEST.part" "$DEST"
    ok=$((ok+1))
    printf '  %-10s %-12s ok\n' "$ACC" "$GENE"
  else
    rm -f "$DEST.part"
    failed=$((failed+1))
    printf '%s\t%s\n' "$ACC" "$GENE" >> "$OUT/FAILED.txt"
    printf '  %-10s %-12s FAILED\n' "$ACC" "$GENE"
  fi
  sleep "$SLEEP"
done < "$LIST"

{
  echo "source: https://alphafold.ebi.ac.uk/api/prediction/<accession> -> pdbUrl"
  echo "licence: CC-BY-4.0 (EMBL-EBI / DeepMind AlphaFold Protein Structure Database)"
  echo "model_version: resolved per accession from the API (fallback ${VERSION})"
  echo "fetched_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "downloaded: ${ok}"
  echo "already_present: ${skipped}"
  echo "failed: ${failed}"
  echo "note: the per-residue pLDDT is the B-factor column of each ATOM record."
} > "$OUT/PROVENANCE.txt"
cat "$OUT/PROVENANCE.txt"
[ "$failed" -eq 0 ] || echo "retry the failures listed in $OUT/FAILED.txt"
exit 0
