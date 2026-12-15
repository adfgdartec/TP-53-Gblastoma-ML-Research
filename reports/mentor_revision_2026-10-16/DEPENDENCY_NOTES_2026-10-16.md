# Dependency snapshots

The dependency files retain the exact source code and configuration read by this task. Some original scripts were untracked before this task. The dependency snapshot JSON maps their dated snapshot filenames back to the original repository paths. The original files were not overwritten.

Raw-input reproduction requires the repository structure, the input files and checkpoints in source_input_manifest_2026-10-16.json, and the original dependency paths. Restore snapshots only into a fresh checkout with absent destination files. The dated scripts deliberately refuse to overwrite result files. They are not an in-place rerun command for this already populated output directory.

The flat export is intended for result inspection and Claude handoff. It is not a standalone distribution of the raw expression matrices, pretrained weights, or the entire repository.
