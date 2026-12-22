# Practical notebooks

Open the notebooks from the repository root or its `notebooks/` directory. Install the optional `requirements-notebooks.txt` packages for interactive visualizations. The Python scripts are the single source of truth for data preparation, training and metrics.

| Notebook | Requirements | Activity |
| --- | --- | --- |
| [Book to QA: preprocessing](Book_to_QA_Preprocessing.ipynb) | Python, optional matplotlib | Extract, inspect, chunk and record provenance |
| [Book to QA: Synthetic Data Kit](Book_to_QA_Synthetic_Data_Kit.ipynb) | Python; optional vLLM/SDK GPU stack | Generate, curate and export QA pairs |
| [SFT on Colab](SFT_Colab.ipynb) | Python; optional training GPU stack | Prepare chat data and train LoRA adapter |
| [GRPO on Colab](GRPO_Colab.ipynb) | Python; optional training GPU stack | Score completions and continue SFT |
| [Evaluation](Evaluation.ipynb) | Python, optional matplotlib | Interpret exact accuracy, schema rate and MAE |

The two supplied QA notebooks have been consolidated into maintained preprocessing and generation labs (no duplicated implementation). The empty placeholder notebook was removed. All notebook outputs are cleared. GPU execution is explicitly opt-in, and the CPU-safe default uses local fixtures rather than fabricating model results.

The enabled SFT notebook writes `runs/demo/` and `outputs/sft/`, so its output can be used directly by the GRPO notebook in the same checkout. Persist both folders before changing runtimes.

For Colab, upload or clone the repository into the runtime and open the notebooks, then ensure the current working directory is the repository root or `notebooks/`. Follow the [software environment instructions](../docs/03-environments.md), especially for GPU dependencies.
