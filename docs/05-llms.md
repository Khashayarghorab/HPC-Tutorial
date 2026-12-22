# 5. LLMs and parameter-efficient fine-tuning

Autoregressive language models estimate distributions over the next token. During generation, a decoding strategy selects tokens from those distributions. Instruction models have been post-trained to follow requests; base pretrained models are primarily next-token predictors.

## Choose the right method

![Next-token inference loop from tokenization through decoding](../assets/training/next-token.png)

*Autoregressive generation repeatedly estimates a token distribution and selects a next token.*

| Method | Changes weights? | Use case |
| --- | --- | --- |
| Prompting | No | Clarify the task or output format |
| Retrieval-augmented generation (RAG) | No | Ground output in retrieved, up-to-date sources |
| SFT | Yes | Teach input-output patterns with labeled examples |
| GRPO | Yes | Optimize a measurable reward over sampled completions |

SFT can improve behavior on a task, but it does not guarantee factual accuracy or replace a retrieval system. In high-consequence settings, independently evaluate all model outputs and require human review.

## Training phases

![Frozen weight matrix plus two trainable low-rank matrices](../assets/training/lora.png)

*Standard LoRA approximates the weight update with a product of two small matrices.*

![Full fine-tuning, LoRA and QLoRA compared](../assets/training/quantization.png)

*The provided training scripts use standard LoRA; QLoRA is a conceptual comparison.*

```mermaid
flowchart LR
    A[Instruction model] --> B[SFT: labeled prompt and response]
    B --> C[LoRA adapter]
    C --> D[GRPO: sample outputs and calculate rewards]
    D --> E[Updated adapter]
    A --> F[Same held-out evaluation]
    C --> F
    E --> F
```

LoRA replaces a full trainable weight update with a low-rank approximation: for a frozen matrix W, the effective weight is W + scaled BA. Only the low-rank matrices are optimized; this commonly lowers training memory and checkpoint size. QLoRA goes further by storing the frozen base model in low precision. The reference exercises use standard LoRA, not 4-bit quantization, to minimize dependency and hardware differences.

## Two data paths in this project

1. **Document QA:** evidence-based questions and text answers from permitted books or manuals, followed by review and optional SFT.
2. **Structured classification:** a fictional five-level task, with deterministic labels for a controlled SFT/GRPO exercise.

The data paths share training infrastructure but cannot be mixed indiscriminately. A general QA answer has no automatically verifiable ordinal label. GRPO rewards must be designed for the target contract.

## Exercise

Estimate approximate weight memory for a 0.5B and 3B parameter model at 16 bits. Then list additional training memory costs. Explain why a larger model with a lower batch size might still exceed available VRAM.

Next: [Dataset construction](06-data.md).
