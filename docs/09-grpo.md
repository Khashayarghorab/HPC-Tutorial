# 9. Group relative policy optimization (GRPO)

GRPO is a reinforcement-learning method for language models. For each prompt, it generates a group of completions, scores them using reward functions, and uses relative rewards within the group to guide policy updates. It does not require a separately trained value model in the standard GRPO formulation. The exact loss and normalization depend on the implementation.

## Reference reward design

![Reward components and maximum score for the fictional task](../assets/training/reward-design.png)

*Illustrative reward contract used by the course scripts.*

![One prompt leads to four completions with example reward values](../assets/training/grpo-group.png)

*Illustrative response group: relative reward scores drive the update, not reported model performance.*

The task is fictional ordinal classification. Each completion is parsed as strict JSON with the exact required keys and valid types. Invalid output receives zero reward. A valid schema receives 0.2; accuracy uses ordinal label distance independently for likelihood and impact:

| Absolute difference in label index | Per-field reward |
| ---: | ---: |
| 0 | 2.00 |
| 1 | 1.00 |
| 2 | 0.25 |
| 3 or 4 | 0.00 |

Total reward is the format bonus plus both ordinal rewards; the maximum is 4.2. An exact prediction for one field and a one-level miss for the other receives 3.2 if the schema is valid. This encourages nearby labels but does not evaluate factual rationale quality. A different task needs validated task-specific rewards.

Implementation: [common.py](../scripts/common.py). The functions accept raw strings or conversational completions. Malformed output is not silently repaired. Unit tests cover exact, invalid, and off-by-one scores.

## Run a small training experiment

Start from the **risk SFT adapter** (not general QA). From the active training environment:

```bash
python scripts/grpo_train.py --data runs/demo/train.jsonl \
  --sft-adapter outputs/sft --out outputs/grpo \
  --steps 20 --num-generations 4 --generation-batch-size 4
```

On ARC:

```bash
sbatch --partition="$GPU_PARTITION" scripts/slurm_grpo.sbatch \
  --data runs/demo/train.jsonl --sft-adapter outputs/sft \
  --out outputs/grpo --steps 20
```

On Colab, see [GRPO_Colab.ipynb](../notebooks/GRPO_Colab.ipynb).

## TRL configuration and compute cost

The example targets [TRL 0.23.0](https://huggingface.co/docs/trl/v0.23.0/en/grpo_trainer). It updates the existing PEFT adapter, uses a single GPU, a generation batch of four sequences with four completions per prompt, temperature 0.8, completion limit 128 tokens, and `loss_type="dapo"`. The generation batch must be divisible by the number of completions, which must be at least two. It does not run vLLM for training generation.

With `beta=0.0`, KL regularization against a reference is disabled. That is a deliberate small-lab choice to reduce implementation overhead. A scientific experiment using a KL penalty against the SFT policy should establish the reference explicitly (e.g., merge SFT adapters into a base checkpoint, then train a new adapter against that reference) and document it. Merely disabling the active adapter is not equivalent to referencing the SFT policy.

A nominal group of four completions for one prompt increases generation compute relative to SFT. Do not interpret the generation batch as four independent prompts or multiply it by four again. Adjust group size and token limits jointly if the job runs out of memory. Keep multiple distinct prompts in the dataset and inspect whether reward variance within groups is nonzero.

## Monitor and diagnose

- **All rewards equal:** no within-group ranking signal; inspect generated examples and reward design.
- **Invalid JSON:** inspect raw samples, model chat template, SFT quality and token truncation.
- **OOM:** reduce generation batch/group size coherently, shorten completion limits, or select a smaller model.
- **Higher rewards but worse external metrics:** inspect reward hacking and report the trade-off.
- **No improvement:** this is a valid outcome; do not tune on the final test set.

Next: [Evaluation](10-evaluation.md).
