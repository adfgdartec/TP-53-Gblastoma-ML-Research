#!/usr/bin/env python3
"""Fetch AlphaMissense substitution tables missing from SKCM/LUAD only."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "reports/cpu-run/audit"
AM_DIR = ROOT / "data/external/alphamissense"
GATE = AUDIT / "gate0_environment_and_coverage.json"
UNIPROT = ROOT / "data/external/uniprot_human_reviewed.tsv.gz"
URL = "https://alphafold.ebi.ac.uk/files/AF-{accession}-F1-aa-substitutions.csv"
WORKERS = 24


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def mappings() -> tuple[dict[str, str], dict[str, str]]:
    by_gene: dict[str, str] = {}
    by_name: dict[str, str] = {}
    with gzip.open(UNIPROT, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            accession = row["Entry"].strip()
            gene = row["Gene Names (primary)"].strip().upper()
            entry = row["Entry Name"].strip().upper()
            if gene:
                by_gene.setdefault(gene, accession)
            if entry:
                by_name[entry] = accession
    return by_gene, by_name


def existing_accessions() -> set[str]:
    result: set[str] = set()
    for path in AM_DIR.glob("*_aa_substitutions.csv"):
        try:
            result.add(path.name.removesuffix("_aa_substitutions.csv").rsplit("_", 1)[1])
        except IndexError:
            continue
    return result


def fetch_one(gene: str, accession: str) -> dict[str, Any]:
    destination = AM_DIR / f"{gene}_{accession}_aa_substitutions.csv"
    if destination.is_file() and destination.stat().st_size > 50:
        return {"gene": gene, "accession": accession, "status": "already_present", "bytes": destination.stat().st_size}
    temp = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, 4):
        try:
            request = urllib.request.Request(
                URL.format(accession=accession),
                headers={"User-Agent": "TP53-GBM-research/1.0 (academic)"},
            )
            digest = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(request, timeout=180) as response, temp.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            if size <= 50:
                raise RuntimeError(f"response too small: {size} bytes")
            os.replace(temp, destination)
            return {
                "gene": gene,
                "accession": accession,
                "status": "downloaded",
                "bytes": size,
                "sha256": digest.hexdigest(),
                "source_url": URL.format(accession=accession),
            }
        except (OSError, RuntimeError, urllib.error.URLError) as exc:
            temp.unlink(missing_ok=True)
            if attempt == 3:
                code = exc.code if isinstance(exc, urllib.error.HTTPError) else None
                return {"gene": gene, "accession": accession, "status": "failed", "http_code": code, "reason": str(exc)}
            time.sleep(attempt * 0.5)
    raise AssertionError("unreachable")


def main() -> int:
    gate = json.loads(GATE.read_text())
    by_gene, by_name = mappings()
    present = existing_accessions()
    requested: dict[str, str] = {}
    unresolved: list[dict[str, str]] = []
    diseases_by_gene: dict[str, set[str]] = {}
    for disease in ("SKCM", "LUAD"):
        coverage = gate["alphamissense_coverage"][disease]
        mnemonics = coverage["missing_uniprot_mnemonics_by_gene"]
        for gene in coverage["missing_genes"]:
            diseases_by_gene.setdefault(gene, set()).add(disease)
            accession = by_gene.get(gene)
            if accession is None and gene in mnemonics:
                accession = by_name.get(mnemonics[gene].upper())
            if accession is None:
                unresolved.append({"gene": gene, "diseases": ",".join(sorted(diseases_by_gene[gene])), "reason": "no reviewed human UniProt accession"})
            else:
                requested[gene] = accession
    todo = [(gene, accession) for gene, accession in sorted(requested.items()) if accession not in present]
    reused = len(requested) - len(todo)
    print(f"missing_gene_symbols={len(diseases_by_gene)} resolved={len(requested)} reused_accessions={reused} download_tasks={len(todo)} unresolved={len(unresolved)}", flush=True)
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(fetch_one, gene, accession): (gene, accession) for gene, accession in todo}
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            if index % 100 == 0 or result["status"] == "failed":
                failed = sum(row["status"] == "failed" for row in results)
                print(f"completed={index}/{len(todo)} failed={failed}", flush=True)
    failed = [row for row in results if row["status"] == "failed"]
    downloaded = [row for row in results if row["status"] == "downloaded"]
    manifest = {
        "provenance": {
            "generated_utc": now(),
            "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "source_files": [str(GATE.relative_to(ROOT)), str(UNIPROT.relative_to(ROOT))],
            "source_url_template": URL,
            "license": "CC-BY-4.0 AlphaMissense via AlphaFold DB",
            "workers": WORKERS,
        },
        "requested_missing_gene_symbols": len(diseases_by_gene),
        "resolved_gene_symbols": len(requested),
        "reused_existing_accessions": reused,
        "download_tasks": len(todo),
        "downloaded": len(downloaded),
        "failed": failed,
        "unresolved_data_deficient": unresolved,
        "downloaded_bytes": sum(row["bytes"] for row in downloaded),
        "downloaded_files": downloaded,
    }
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "alphamissense_contrast_fetch.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key not in {"downloaded_files", "failed", "unresolved_data_deficient"}}, indent=2))
    print(f"failed={len(failed)} unresolved_data_deficient={len(unresolved)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
