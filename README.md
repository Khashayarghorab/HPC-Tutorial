# Fine-tuning language models on UCalgary ARC
A hands-on HPC tutorial for researchers who know basic Python and are new to shared GPU clusters. Start with a CPU-only batch job, build question–answer examples, then train a small LoRA adapter and compare its answers with the original model.

| Lab | What you do | Evidence of completion |
| --- | --- | --- |
| 1. Connect and transfer | Sign in, locate files, distinguish login and compute nodes | Locate your project from a new shell |
| 2. Submit a CPU job | Request resources, inspect output and accounting | A completed job ID and log |
| 3. Prepare data | Inspect question–answer records and keep evaluation prompts separate | A validated dataset |
| 4. Train on a GPU | Stage a model, submit a Slurm job and save an adapter | Adapter directory and training log |
| 5. Evaluate | Generate baseline and adapted responses to identical prompts | A JSONL comparison you can score |
| Extension | Turn a longer document into candidate Q&A with vLLM | A curated set of grounded examples |

## 1. Connect and transfer
You need an ARC account and access to a GPU partition for labs 4–5. From off campus, connect to the university VPN. From a terminal (PowerShell, macOS, or Linux), enter `ssh YOUR_USERNAME@arc.ucalgary.ca`. Open OnDemand is the browser alternative. Its terminal is useful for shell commands. Request compute resources before running a notebook that uses a GPU.

Download this repository to your own computer. From its parent directory, copy it with `scp -r HPC-Tutorial YOUR_USERNAME@arc-dtn.ucalgary.ca:~/` (adjust the folder name if you unzipped a GitHub download). On ARC run `cd ~/HPC-Tutorial && pwd && ls`. Use the login node to edit files, inspect the queue and submit jobs. The scheduler assigns the compute node. See [ARC access instructions](https://rcs.ucalgary.ca/Connecting_to_RCS_HPC_Systems).

## 2. Run a first batch job
From the repository root:
```bash
sbatch jobs/hello.sbatch
squeue -u "$USER"
```
Record the numeric job ID. Replace 12345 with it in `cat slurm-12345.out` and `sacct -j 12345 --format=JobID,State,Elapsed,ExitCode`. Submission only means Slurm accepted the request. A successful log contains the allocated hostname and the number of validated examples. Use `scancel 12345` to cancel your own job. Without ARC, run `python lab.py validate` locally with Python 3.10 or later.

## 3. Build a training dataset
Open `data/train.jsonl`. Each line is one JSON object with a question and an answer. The supplied examples teach a fictional lab's naming rules. Read this source policy: **prefix experiment IDs with LARK; store notes in field-notes; mark reviewed runs CHECKED.** Add two questions in your own words and check that each answer follows the policy. Run the validator again. Training uses only the train file. The separate evaluation questions test paraphrases of these same rules. They do not test generalization to a new document.

For longer source material, follow [the document-to-Q&A workshop notebook](notebooks/document-to-qa.ipynb). Treat it as a separate advanced lab with its own dependencies. Start with a document you can share, inspect chunks, generate candidate questions, and verify every answer against its passage. For multiple documents split by source **before** generating variants so near-duplicate passages do not span training and evaluation.

## 4. Prepare the environment and train
On Linux use a Python 3.10 or 3.11 environment with a CUDA-compatible PyTorch installation. On ARC use `module avail` to identify supported Python and GPU software. Follow local procedures for installing packages and staging downloads. From the project root on an appropriate setup node:
```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda)"
python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-135M-Instruct', local_dir='base-model')"
sinfo -o '%P %G %l'
```
Stage the model before submission so the job can read it offline. If the cluster cannot download it, download it on another machine and transfer the directory. Choose a partition that grants your account one GPU and supply its actual name:
```bash
sbatch --partition=YOUR_GPU_PARTITION jobs/finetune.sbatch
```
Adapt the GPU request to your partition if it requires a GPU type or account. The script requests one GPU, two CPU cores, 8 GB host memory and 30 minutes as starting values. It runs training followed by evaluation. LoRA updates small matrices attached to query and value projections while the base model stays frozen. The training loss ignores prompt tokens and scores the answer plus its end token. See [RCS job submission guidance](https://rcs.ucalgary.ca/Running_jobs).

## 5. Inspect and interpret results
Read the log for GPU name, trainable parameter count and epoch loss. The job writes to `runs/JOB_ID/`. Open `comparison.jsonl`: each row contains the prompt, expected answer and both generated answers. Score each response against the source rule (1 correct, 0 incorrect); accept equivalent wording. Report both totals, number of questions, model, GPU and elapsed time. Keep one example where training failed to help. Three examples demonstrate the workflow; they cannot establish model quality. For a larger study, reserve a development split for tuning and keep a final test set untouched.

## Diagnose common failures
| Symptom | Check and action |
| --- | --- |
| SSH times out | Verify VPN or campus network and hostname. |
| Job stays pending | Inspect `squeue -j JOB_ID -o '%T %R'` for the reason. Check partition eligibility and requested time. |
| CUDA unavailable | Check allocated GPU in the job log and CUDA support in the active PyTorch installation. |
| Model missing | Confirm `base-model/config.json` exists from the project root. |
| Time limit or memory failure | Inspect job state with sacct. Identify whether host RAM, GPU memory or elapsed time caused the failure before changing the request. |
| Adapter answers look unchanged | Inspect individual responses and training loss. Increase the variety of verified examples and compare on a separate development set. |

## Portfolio exercise
Publish your own run summary with the software versions, scheduler request, elapsed time, dataset size, evaluation rubric and one paired response. Remove account identifiers from logs. The repository includes teaching inputs and scripts; measured ARC results require a completed run.
