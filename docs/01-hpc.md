# 1. High-performance computing fundamentals

HPC is a shared computational infrastructure. Clusters distribute work across networked machines rather than requiring every researcher to own a workstation. This lets jobs request more CPU cores, RAM, GPUs or wall time than a personal computer can supply.

## Architecture

![Workstation, login node, Slurm, compute nodes and shared storage](../assets/hpc/cluster-architecture.png)

*An HPC cluster separates login work, scheduling, compute resources, and shared storage.*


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

![Comparison of ARC, Colab, DGX Spark and a local GPU](../assets/hpc/compute-environments.png)

*Select the compute platform according to the resources and operating constraints.*

| Environment | Advantages | Limitations |
| --- | --- | --- |
| Local | Immediate feedback, no queue, full control | Limited hardware and uptime |
| Colab | Low setup friction, interactive GPU sessions when available | Runtime limits and volatile storage |
| Slurm HPC | Shared accelerators, batch jobs, repeatability | Queue delays, resource limits, site-specific policies |

## Resource vocabulary

![Schematic comparing fewer CPU cores with many GPU parallel execution units](../assets/gpu/cpu-vs-gpu.png)

*Conceptual CPU and GPU layouts, not literal chip designs.*

![16-bit model weight storage examples and additional training memory components](../assets/gpu/memory-budget.png)

*Model weights are only one component of total training memory.*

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
