# 1. High-performance computing fundamentals

HPC is a shared computational infrastructure. Clusters distribute work across networked machines rather than requiring every researcher to own a workstation. This lets jobs request more CPU cores, RAM, GPUs or wall time than a personal computer can supply.

## Architecture

```mermaid
flowchart LR
    A[Laptop or terminal] --> B[Login node]
    B --> C[Slurm scheduler]
    C --> D[CPU compute node]
    C --> E[GPU compute node]
    B --> F[(Shared persistent storage)]
    D --> F
    E --> F
    E --> G[(Job scratch)]
```

| Component | Purpose | Typical work |
| --- | --- | --- |
| Login node | Entry point shared by many users | Edit code, inspect small files, submit jobs |
| CPU node | General computation | Text extraction, data preparation, CPU simulations |
| GPU node | Accelerator workloads | LLM inference and training |
| Scheduler | Allocation and fair sharing | Resource requests, job queues, job history |
| Shared storage | Data visible to multiple nodes | Code, datasets and final artifacts |
| Scratch storage | Temporary job data | Cache, intermediate outputs, temporary copies |

Avoid training, large preprocessing, installation builds or running long-lived servers on login nodes. Ask for an interactive or batch allocation.

## Local machine, notebook platform, and HPC

| Environment | Advantages | Limitations |
| --- | --- | --- |
| Local | Immediate feedback, no queue, full control | Limited hardware and uptime |
| Colab | Low setup friction, interactive GPU sessions when available | Runtime limits and volatile storage |
| Slurm HPC | Shared accelerators, batch jobs, repeatability | Queue delays, resource limits, site-specific policies |

## Resource vocabulary

- **CPU cores:** tokenization, file reading, preprocessing and workers.
- **System RAM:** host memory requested with `--mem`; it is not GPU memory.
- **GPU VRAM:** weights, activations, gradients, optimizer states and inference cache.
- **Wall time:** maximum elapsed job duration, not CPU time.
- **Partition:** scheduler grouping of resources. Hardware and access policies vary.
- **Job array:** multiple independent executions of a batch script with different indices.

For intuition, one billion parameters stored in 16-bit precision require about 2 GB just for weights (decimal units). Training consumes additional memory for activations and optimizer state; quantization reduces weight storage, not every component of the memory footprint.

## Exercise

On a system where Slurm is available, inspect `hostname`, `sinfo`, and `squeue -u "$USER"`. In an allocated GPU job, run `nvidia-smi` to see the assigned GPU and memory. Do not interpret the login node's hardware as your allocation.

Next: [ARC access](02-arc-access.md).
