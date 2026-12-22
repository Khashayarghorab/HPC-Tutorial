# 12. Advanced concepts: distributed training and vision-language models

These illustrations introduce the next steps beyond the course's current single-GPU language-model training implementation. They are conceptual explanations, not validated distributed or VLM training recipes.

## Data and model parallelism

![Comparison of data parallelism and model parallelism](../assets/advanced/parallelism.png)

**Data parallelism** replicates a model on multiple devices, splits the work among them and synchronizes gradients. **Model parallelism** distributes the model computation or parameters across devices. Large training workloads can combine several parallelism strategies. Sharded data-parallel systems can also distribute parameters, gradients and optimizer states. Before changing this tutorial to use multiple devices, choose a supported training framework, test process initialization, verify effective batch size and gradient synchronization, and profile communication overhead.

## Vision-language models

![Visual and textual inputs converge on a language model](../assets/advanced/vlm-architecture.png)

A common VLM architecture uses a vision encoder to obtain image features, a model-specific transformation to align them with the language model, and a tokenizer for text. Different architectures use different methods to combine modalities. A training dataset may contain permitted images, text prompts, and task-specific targets. Unlike the text-only scripts in this repository, VLM training requires model-specific processors, image handling and evaluation of visual grounding, not just textual output validity.

These topics are future implementation directions. The repository's current executable reference recipes remain single-GPU, text-only LoRA SFT, GRPO and inference.

Return to [the course overview](../README.md).
