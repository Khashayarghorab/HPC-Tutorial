# 3. Python and GPU software environments

Separate the system software supplied by the cluster from Python dependencies you control. The system module set, GPU driver and PyTorch wheel must be mutually compatible. Do not copy a Windows or Colab environment to Linux.

## Inspect and load modules

```bash
module avail
module list
# After identifying appropriate site-provided names:
module load YOUR_PYTHON_MODULE
python --version
```

The uppercase name is a placeholder. Some sites use a module-provided Python and others recommend conda or a container. Read [ARC software management](https://rcs.ucalgary.ca/Managing_software_on_ARC) and [Conda on ARC](https://rcs.ucalgary.ca/Conda_on_ARC).

## CPU data environment

From the repository root:

```bash
bash scripts/create_env.sh .venv
source .venv/bin/activate
python -m pip check
```

For only plain text, smoke tests, and metrics, Python alone is sufficient. Install optional PDF/EPUB readers via `requirements-data.txt`. Install Jupyter using `python -m pip install -r requirements-notebooks.txt` if desired.

## Training environment

![Layered GPU driver, PyTorch, Transformers, PEFT, TRL and project dependencies](../assets/hpc/environment-stack.png)

*The training stack depends on compatible hardware, drivers and software versions.*

Use a separate Python 3.10 or 3.11 environment (recommended for the pinned teaching stack). On a compute allocation, create and activate it:

```bash
python -m venv .venv-train
source .venv-train/bin/activate
# Install the PyTorch CUDA build recommended by the cluster FIRST.
# Consult https://pytorch.org/get-started/locally/ and the site GPU guidance.
python -m pip install -r requirements-train.txt
python -m pip check
```

Conda alternative after initialization:

```bash
conda create -n hpc-llm python=3.11
conda activate hpc-llm
# Install the compatible PyTorch build, then:
python -m pip install -r requirements-train.txt
```

The requirements pin the major training libraries to a documented TRL release. PyTorch is deliberately site-selected, not assigned one CUDA wheel for all clusters. Do not install unrelated training and serving stacks into the same environment; they may require different torch builds.

Verify **inside a GPU allocation**, not a login shell:

```bash
nvidia-smi
python - <<'PY'
import torch, transformers, trl, peft
print("torch", torch.__version__, "CUDA build", torch.version.cuda)
print("CUDA available", torch.cuda.is_available())
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0), "BF16", torch.cuda.is_bf16_supported())
print(transformers.__version__, trl.__version__, peft.__version__)
PY
```

An installed CUDA toolkit is not always required by a PyTorch wheel (the wheel may bundle runtime libraries); the driver still must support them. Avoid loading conflicting toolkit modules. BF16 is selected by scripts only when the GPU reports support.

## Serving environment (optional)

![Separate CPU data, training, serving and notebook environments](../assets/hpc/environment-isolation.png)

*Use separate environments to avoid conflicting accelerator-library dependencies.*

Follow the [vLLM installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/) for your GPU and installed driver. In a separate clean environment, install `synthetic-data-kit` and `requirements-data.txt`, and confirm the CLI versions. Choose an explicitly supported vLLM build.

```bash
python -m pip install synthetic-data-kit -r requirements-data.txt
synthetic-data-kit --help
vllm --version
python -m pip freeze > serving-environment.txt
```

No exact universal SDK/vLLM build is asserted; use [official SDK docs](https://github.com/meta-llama/synthetic-data-kit/blob/main/DOCS.md) and record versions after testing.

## Persistent model cache and experiment provenance

Configure Hugging Face caching only in a permitted, persistent location with enough space; scratch caches may be deleted. Set `HF_HOME` to an absolute path there. If a model is gated, use the approved authentication flow and never add tokens to scripts or Git. After a successful install:

```bash
mkdir -p runs/environment
python -m pip freeze > runs/environment/requirements-resolved.txt
python --version > runs/environment/python.txt
```

Save a model commit revision and data checksum with each experiment.

Next: [Slurm scheduling](04-slurm.md).
