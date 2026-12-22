# 11. Inference and deployment

Model deployment starts with a reproducible inference contract. The reference project supports offline batch predictions on CPU or GPU and Slurm batch jobs. It does not deploy a production safety service.

## Adapter artifacts

![Base model, adapter and tokenizer converge on generation, then validation](../assets/deployment/adapter-artifacts.png)

*Adapter-based inference requires a compatible base model, adapter, and tokenizer.*

An adapter-only release is lightweight but requires the exact matching base model and a compatible PEFT stack. A merged checkpoint incorporates adapter updates into base weights and is much larger; redistribution still depends on the base-model license. Merging is not a way to bypass access restrictions.

Preserve:
- Base model ID and immutable revision.
- Adapter weights and configuration.
- Tokenizer and chat template.
- Training metadata and environment export.
- Evaluation results and dataset documentation.
- Inference prompt, decoding and output contract.

The repository intentionally excludes actual weights and outputs from Git. Share authorized artifacts via a versioned model registry or other approved storage.

## Batch inference

```bash
python scripts/infer.py --data runs/demo/ood_test.jsonl \
  --adapter outputs/grpo --out runs/predictions/grpo-ood.jsonl
```

For new inputs, provide the required `id`, `hazard` and `context` fields. A ground-truth `output` field is not necessary for inference. The risk-task inference script checks the adapter task and base model, then writes JSONL records with ID and raw prediction text. The output filesystem must support hard links for the exclusive publication step; validate the schema downstream with `common.valid_risk`. Evaluation of new unlabeled scenarios requires independently assigned labels.

On ARC:

```bash
mkdir -p logs
sbatch --partition="$GPU_PARTITION" scripts/slurm_infer.sbatch \
  --data runs/demo/ood_test.jsonl --adapter outputs/grpo \
  --out runs/predictions/grpo-ood.jsonl
```

The CLI is a sequential teaching implementation (not optimized throughput). For real batch workloads measure latency, throughput, memory, and invalid output rates. Consider batched tokenization or an appropriate serving engine after validating correctness.

## Serving considerations

![Client, access gateway, model worker, validation and response](../assets/deployment/service.png)

*Conceptual serving architecture; the tutorial does not deploy a production endpoint.*

The QA lab uses vLLM on loopback for local inference. A service would additionally require authorized access, transport protection, resource/rate limits, input/output validation, audit logging with data minimization, and a model rollback strategy. Use cluster-approved deployment arrangements. Never directly expose an unauthenticated endpoint or send sensitive research data to an unauthorized service.

## Publication checklist

- Include source scripts, documented commands and small authorized examples.
- Record the environment actually used and model revisions.
- Re-run the CPU smoke test and the GPU recipe on your target hardware.
- Treat synthetic-model output as untrusted and perform expert review where relevant.
- Remove credentials, private file paths, confidential materials, large artifacts and notebooks' private outputs.
- Document limitations and negative results.
- Confirm distribution rights for any dataset/model/slides before publishing.

Next: [References](references.md).
