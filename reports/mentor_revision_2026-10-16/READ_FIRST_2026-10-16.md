# Final verified handoff

Use CLAUDE_MENTOR_REVISION_VERIFIED_2026-10-16.zip.

The final register is paper_ready_numbers_final_2026-10-16.json. The final verification is verification_results_verified_2026-10-16.json. The final index is KEY_NUMBERS_VERIFIED_2026-10-16.txt. MANIFEST_VERIFIED_2026-10-16.txt lists every other file. These replace the earlier entrypoint and index instructions; all earlier artifacts are retained without overwriting.

For E1 use provenance_followups_verified_2026-10-16.json/E1_primary_selected_distinct_proteins. This keeps the existing loader-selected tables and counts each protein accession once. The same artifact separately records the original per-gene table sum and the sum over all available distinct accessions. Those are different pools. Multiple accession files exist for some genes; the existing loader selects the last nonempty table in sorted filename order. The gene-to-accession mapping was not independently validated. No mapping or frozen verdict was changed.

All other part statuses and missing work remain as analysis_status_2026-10-16.json records. A lacks historical definition commits for untracked engine code. C2 lacks complete model mapping of the original universe. C4 is skipped by decision. F lacks original named manuscript figures and a matched seed-average comparison. The source fixture restriction on full reproduction is recorded in REPRODUCTION_CONSTRAINTS_2026-10-16.md. The analytical pipeline and mandatory numerical checkpoints reproduce. This is a partial scientific handoff with explicit NOT_COMPUTED items, not a claim that missing experiments were completed.

The verification count in verification_results_verified_2026-10-16.json applies to source transcription, numerical set/draw checks and PDF properties. It does not validate gene-to-accession correctness or historical prespecification.
