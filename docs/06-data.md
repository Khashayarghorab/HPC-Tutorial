# 6. Dataset construction: document QA and structured labels

Good datasets are the foundation of reproducible fine-tuning. This module develops two distinct learning paths.

## A. Document-based question-answer generation

![Document extraction, chunking, generation, filtering and export workflow](../assets/data/qa-pipeline.png)

*End-to-end document-to-QA pipeline used in this module.*


Use material you have permission to process and publish. The included sample text is an original short HPC explanation, so preprocessing can run without downloading a book. PDF extraction requires selectable text; scanned pages need OCR (not implemented). EPUB processing follows the spine order.

### Extract and chunk

![Source spans with overlapping chunks C1, C2 and C3](../assets/data/chunk-overlap.png)

*Shared context can appear in neighboring chunks; keep related content in one dataset group.*

```bash
python scripts/book2qa.py preprocess --book examples/sample_text.md \
  --workdir runs/qa --chunk-tokens 120 --overlap-tokens 15
```

The chunker approximates tokens as four characters each, not a tokenizer-specific count. It limits every chunk, including very long paragraphs, and prefers word boundaries. Increase overlap when an answer may span a boundary, but avoid unnecessary duplicate generation. Inspect `runs/qa/clean.txt`, the text files under `chunks/` and the manifest containing the original filename and SHA-256.

### Start a model endpoint

Use the optional serving environment from [Module 3](03-environments.md). Run this on an allocated GPU node, not a login node.

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 \
  --port 8000 --max-model-len 8192
```

In a second shell on the **same node**, with the same environment:

```bash
curl --fail http://127.0.0.1:8000/v1/models
python scripts/book2qa.py generate --workdir runs/qa \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --pairs-per-chunk 5 --curate-threshold 8
```

The small example model is convenient for a workflow demonstration, not a recommended expert QA judge. A threshold of 8 is illustrative. Omit `--curate-threshold` to skip the model-based curation. When enabled, curation that rejects every example does **not** fall back to unfiltered data.

Alternatively, pass `--start-vllm` to manage the loopback server automatically. Use an unused `--port`; if the server does not start in time, inspect its log and increase `--timeout` as needed. Never expose an unauthenticated model server to a public/shared interface. For secure remote access, follow cluster policy.

### Understand Synthetic Data Kit

The official SDK exposes document ingestion, generation, curation and format export. This project extracts/chunks sources itself, so the automatic wrapper starts at the SDK `create` step. Each chunk has an isolated folder under `generated/`, with raw output, optional curated output, per-chunk config and normalized pairs.

For a manual demonstration with an authorized PDF, use a fresh output directory and check your installed CLI help:

```bash
mkdir -p runs/sdk-manual/parsed runs/sdk-manual/generated
synthetic-data-kit -c configs/synthetic_data_kit.yaml ingest YOUR_DOCUMENT.pdf \
  -o runs/sdk-manual/parsed
# Inspect the actual parsed filename before running create.
synthetic-data-kit -c configs/synthetic_data_kit.yaml create YOUR_PARSED_FILE.txt \
  --type qa -n 5 -o runs/sdk-manual/generated
# Inspect the generated file's name and contents before curation.
synthetic-data-kit -c configs/synthetic_data_kit.yaml curate YOUR_GENERATED_FILE.json \
  -t 8 -o runs/sdk-manual/curated.json
synthetic-data-kit -c configs/synthetic_data_kit.yaml save-as \
  runs/sdk-manual/curated.json -f jsonl
```

Uppercase filenames are placeholders. CLI output filenames depend on the SDK version. This pathway uses the official [SDK CLI and configuration reference](https://github.com/meta-llama/synthetic-data-kit/blob/main/DOCS.md). Match version and model names before running.

### Export and review

![Quality review checklist covering grounding, answerability, coverage, privacy and splits](../assets/data/qa-review.png)

*Review generated candidates before using them as training data.*

```bash
python scripts/book2qa.py export --workdir runs/qa --output runs/qa-pairs.jsonl
```

Default JSONL uses `question`, `answer`, and `source_chunk`. Optional formats `--format alpaca` and `--format chatml` produce JSON Lines, not a JSON array. The exporter removes exact normalized duplicate questions. It deliberately rejects absent chunk results unless `--allow-partial` is explicit. For a failed generation, diagnose and rerun only the affected chunk with `--chunk-index`. Finished chunks are protected from accidental overwrite; remove a stale lock only after confirming no job is running and its outputs are safe.

Before using generated data:
- Read a stratified sample of raw and retained pairs against the cited chunk.
- Remove unsupported facts, unanswerable or ambiguous questions, near-duplicates, and private information.
- Assess coverage by chapter/topic and verify that answers are complete.
- Keep the source or document groups disjoint across training, validation and test; splitting overlapping chunks at random can leak evidence.
- Record generation model revision, sampling settings, curation acceptance rate, review procedure and final split hashes.

Example QA line:

```json
{"question":"What is a Slurm job?","answer":"A resource request submitted to the scheduler to execute work.","source_chunk":"chunk_00000.txt"}
```

See [QA notebooks](../notebooks/README.md) for an interactive inspection lab. Use `examples/qa.jsonl` as a reviewed toy input if the GPU serving stack is unavailable.

### Scale with a Slurm array

![One manifest fans out to independent Slurm tasks then merges verified results](../assets/hpc/slurm-array.png)

*Each Slurm task processes a separate chunk; task execution may be concurrent.*

From repository root after preprocessing, activate the **serving** environment through `HPC_VENV` or `HPC_ENV_SETUP`. Get the chunk count from the manifest, then submit a bounded array. Change partition/account to your authorized values.

```bash
mkdir -p logs
COUNT=$(python -c 'import json; print(len(json.load(open("runs/qa/manifest.json"))["chunks"]))')
sbatch --partition="$GPU_PARTITION" --array="0-$((COUNT-1))%2" \
  scripts/slurm_book2qa.sbatch --workdir runs/qa --pairs-per-chunk 5
```

Each array task starts its own vLLM server and writes only its own chunk result. The `%2` limits concurrency. Starting a server for every small chunk is expensive; batch several chunks in one allocation when that is more efficient. Export only after all requested jobs finish successfully.

## B. Structured ordinal dataset

The GRPO example uses a separate fictional task. Its output contract is:

```json
{
  "id": "example-001",
  "hazard": "fictional equipment exercise",
  "context": "Likelihood index 4/5; impact index 2/5.",
  "output": {
    "likelihood": "high",
    "impact": "low",
    "rationale": ["Provided likelihood band is 4.", "Provided impact band is 2."]
  }
}
```

The five labels run from `very_low` to `very_high`, representing indices 1 through 5. These labels are **artificial exercise targets**, not a risk matrix for real-world decisions.

```bash
python scripts/create_demo_data.py --out runs/demo
```

The generator creates 100 training, 25 same-template test and 25 reformulated-template test records. The two test sets use distinct IDs; all contain the same combinations of artificial bands. This tests formatting and wording changes only, not real-world distribution shift. In a research study, use independent groups of scenarios, stronger held-out sources, validation data for tuning, and expert-vetted labels.

Next: [Supervised fine-tuning](07-sft.md).
