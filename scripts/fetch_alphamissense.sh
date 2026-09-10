#!/usr/bin/env bash
# Fetch AlphaMissense per-substitution pathogenicity for the same accessions.
#
# LICENCE: same AlphaFold DB distribution, CC-BY-4.0. Cite Cheng et al. 2023.
# Each file is `protein_variant,am_pathogenicity,am_class` for EVERY amino-acid
# substitution in the protein, e.g. `R175H,0.9987,LPath` -- which joins directly
# to HGVSp_Short with the leading `p.` removed.
#
# READ THIS BEFORE USING IT AS THE VARIANT-EFFECT SCORE: config/validator.yaml
# sets `esm1b_cutoff: -10.0`, which is on ESM1b's scale. AlphaMissense is 0-1.
# Substituting it means Ishaan must choose a new cutoff and record it in the
# threshold_change_log BEFORE any verdicts are looked at. Otherwise use it only
# as a supporting column and keep ESM1b for the gate.
#
#   bash scripts/fetch_alphamissense.sh
set -uo pipefail
cd "$(dirname "$0")/.."

LIST=data/external/alphafold_accessions.tsv
OUT=data/external/alphamissense
SLEEP=0.3
AGENT="TP53-GBM-research/1.0 (academic; contact via repository)"
while [ $# -gt 0 ]; do
  case "$1" in
    --list)  LIST="$2"; shift 2 ;;
    --out)   OUT="$2";  shift 2 ;;
    --sleep) SLEEP="$2"; shift 2 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[ -s "$LIST" ] || { echo "accession list not found: $LIST" >&2; exit 2; }
mkdir -p "$OUT"

ok=0; skipped=0; failed=0
: > "$OUT/FAILED.txt"
while IFS=$'\t' read -r ACC GENE; do
  [ -z "${ACC:-}" ] && continue
  DEST="$OUT/${GENE}_${ACC}_aa_substitutions.csv"
  if [ -s "$DEST" ]; then skipped=$((skipped+1)); continue; fi
  URL="https://alphafold.ebi.ac.uk/files/AF-${ACC}-F1-aa-substitutions.csv"
  if curl -sSfL --retry 3 --retry-delay 2 --max-time 120 -A "$AGENT" \
       -o "$DEST.part" "$URL" && [ -s "$DEST.part" ]; then
    mv "$DEST.part" "$DEST"; ok=$((ok+1)); printf '  %-10s %-12s ok\n' "$ACC" "$GENE"
  else
    rm -f "$DEST.part"; failed=$((failed+1))
    printf '%s\t%s\n' "$ACC" "$GENE" >> "$OUT/FAILED.txt"
    printf '  %-10s %-12s FAILED\n' "$ACC" "$GENE"
  fi
  sleep "$SLEEP"
done < "$LIST"

{
  echo "source: https://alphafold.ebi.ac.uk/files/AF-<accession>-F1-aa-substitutions.csv"
  echo "licence: CC-BY-4.0 (AlphaMissense, Cheng et al. 2023, via AlphaFold DB)"
  echo "columns: protein_variant,am_pathogenicity,am_class"
  echo "fetched_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "downloaded: ${ok}"; echo "already_present: ${skipped}"; echo "failed: ${failed}"
  echo "caution: am_pathogenicity is 0-1, NOT the ESM1b scale the validator cutoff assumes."
} > "$OUT/PROVENANCE.txt"
cat "$OUT/PROVENANCE.txt"
exit 0
