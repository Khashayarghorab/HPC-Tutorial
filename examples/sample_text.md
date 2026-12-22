# Computing on a shared cluster

A cluster is a collection of networked computers called nodes. Login nodes
are used for lightweight tasks such as editing scripts and submitting batch
jobs. Compute nodes execute resource-intensive programs. A scheduler allocates
resources and manages job queues.

Slurm is a commonly used workload manager. The sbatch command submits a batch
script, squeue displays active jobs, and sacct reports accounting information
for completed jobs. A job requests resources such as CPUs, memory, GPUs and
wall time.

When training a language model, supervised fine-tuning teaches the model using
examples of desired inputs and outputs. Low-rank adaptation (LoRA) trains small
additional matrices rather than all base model parameters. Evaluation on held-out
data helps determine whether an improvement generalizes beyond training examples.

JSON Lines stores one JSON value per line. Each question-answer record can be
converted into a user message followed by an assistant response. Synthetic
examples need quality checks and manual review before use in a training dataset.
