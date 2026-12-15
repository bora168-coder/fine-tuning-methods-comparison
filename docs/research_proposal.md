# Research Proposal

## Comparing Full Fine-Tuning and LoRA for sentiment Classification: Accuracy and Efficiency on Limited Hardware

- **Student**: Ponloeng Bora
- **Student ID**: 0006580
- **Supervisor**: Dr. [Supervisor Name]
- **University**: ACLDEDA UNIVERSITY OF BUSINESS
- **Date**: 12 December 2026

---

## 1. Introduction

Large pretrained language models, such as RoBERTa (Liu et al., 2019), can be adapted to new tasks by fine-tuning them on a small labeled dataset. The standard method, full fine-tuning, updates every weight in the model. This gives strong results, but it need a lot of GPU memory and stores a full copy of the model for each task.

Parameter-efficient fine-tuning (PEFT) methods try to solve this problem. One popular method is LoRA (Low-Rank Adaptation), proposed by Hu et al. (2021). LoRA freezes the orignal weights and trains only small low-rank matrices added to some layers. This reduces the number of trainable wieghts by a large amount.

For students and small teams, GPU memory is often the main limit. This study tests whether LoRA can keep the accuracy of full fine-tuning while using fewer resources on consumer GPU (NVIDIA RTX 40460, 8 GB VRAM).

## 2. Problem Statement

Full fine-tuning is acccurate, but it is expensive in GPU memory, training time and storage. LoRA promises costs, but it is not clear how much accuracy it loses, and whether its efficiency gains are large for a small model on consumer hardware.

There is a need for a fair, controlled comparison of the two methods, using the same base model, the same data split, the same evaluation metrics and repeated runs with different random seeds.