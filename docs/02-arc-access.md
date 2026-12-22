# 2. Accessing University of Calgary ARC

ARC is operated by Research Computing Services (RCS). You need an eligible, approved account and authorization to access the data you intend to process. Follow the current [ARC Cluster Guide](https://rcs.ucalgary.ca/ARC_Cluster_Guide) rather than assuming older account or storage policies still apply.

## Connection

![Connection flow from workstation to compute node through SSH and Slurm](../assets/hpc/arc-access.png)

*Illustrative access and resource-allocation workflow; use current RCS instructions.*

Use a supported SSH client (Windows OpenSSH/WSL, macOS Terminal, or Linux). Off campus, follow the university's [connection and VPN instructions](https://rcs.ucalgary.ca/Connecting_to_RCS_HPC_Systems).

```bash
ssh YOUR_UCIT_USERNAME@arc.ucalgary.ca
hostname
pwd
whoami
```

Replace the uppercase placeholder locally. Verify the SSH host key through an official channel before accepting an unfamiliar key. Never include real account details in shared scripts. Open OnDemand is another option if enabled; use its interactive application interface to request the resources you need.

## Transfer code and data

The RCS guide documents a dedicated data transfer node. From your workstation, use SSH-based tools to transfer approved files. Example: create a directory in your approved persistent location on ARC first, then transfer the code and inputs.

```bash
# From your workstation; change the username and destination.
rsync -avP --exclude '.git' --exclude '.venv' --exclude 'outputs' \
  HPC-Tutorial/ YOUR_UCIT_USERNAME@arc-dtn.ucalgary.ca:~/HPC-Tutorial/
```

Use SFTP or scp if rsync is unavailable. Never move restricted data to a personal notebook service or repository without authorization. See the [RCS data transfer guidance](https://rcs.ucalgary.ca/How_to_transfer_data).

## Filesystems and retention

![Comparison of home, project, scratch and archive storage](../assets/hpc/storage.png)

*Place files according to their lifetime, required access and institutional policy.*

| Storage | What belongs there |
| --- | --- |
| Home | Small source files, environment configuration, modest results |
| Approved work/project space | Larger reusable datasets and checkpoints |
| Scratch | Temporary, replaceable job data |

On ARC, job scratch may be available at `/scratch/$SLURM_JOB_ID` after the allocation starts. Do not hard-code this outside an allocation. Check quotas, backup policy, and retention in [the cluster guide](https://rcs.ucalgary.ca/ARC_Cluster_Guide) and [scratch guidance](https://rcs.ucalgary.ca/How_to_use_ARC_scratch_space). Save valuable model artifacts to durable authorized storage before the job ends.

## Verify hardware and access

```bash
sinfo -o '%P %a %l %D %G'
arc.hardware       # ARC-specific; skip on other clusters
arc.quota          # ARC-specific
```

A listed partition is not necessarily usable by your account. Consult RCS for account requirements and GPU choices. On other institutions, replace the ARC hosts and commands with site-approved equivalents.

Next: [Software environments](03-environments.md).
