# Changelog

## Illustrated edition

- Added 32 original technical PNG illustrations, a course banner, roadmap, worked schematic examples and a searchable illustration catalog.
- Embedded illustrations in the maintained documentation with accessible descriptions and added conceptual VLM and distributed-training topics.
- Added a reproducible Pillow-based figure generator and offline asset/link validation; original slides remain unchanged.

## Final code review

- Restored the original terminal/Linux deck and added a maintained Linux essentials guide.
- Tightened QA and structured input validation, guarded prediction output, and aligned SFT and GRPO notebook paths.
- Added regression and repository consistency checks.

## Repository preparation

- Expanded the original lecture sequence into eleven maintained, self-contained written modules, with direct links to notebooks and original slides.
- Replaced duplicated QA notebook code with shared pipeline calls and added SFT, GRPO and evaluation notebooks. Removed the empty placeholder notebook and notebook checkpoints.
- Corrected Synthetic Data Kit configuration and command paths. Added bounded chunking, provenance, isolated parallel outputs, explicit curation, duplicate handling and validated export.
- Implemented task-specific SFT, GRPO, inference and evaluation CLIs with a deterministic fictional exercise, and added job templates and setup scripts.
- Added versioned training dependencies, environment examples, Git exclusions, tests and GitHub Actions CPU checks.
- Retained all twelve original lecture decks unchanged; documented their differences from the maintained implementation in [slide compatibility notes](docs/slide-notes.md).
- Kept the original MIT license. Excluded original Git internals, private caches, generated run outputs and notebooks' saved outputs from the new package.

See [validation status](docs/validation.md) for the checks carried out and target-hardware limitations.
