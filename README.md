
# Code Repository for the paper "Rethinking Visual-Language-Action Model Scaling: Alignment, Mixture, and Regularization"

## 1. Pre-trained Models

You can download the pre-trained checkpoints from Hugging Face:

* **EEF Relative + OXE:** [Download here](https://huggingface.co/wwwyyy/pretrain-oxe-eef-relative)
* **EEF Relative + RealSimEEFJoint:** [Download here](https://huggingface.co/wwwyyy/pretrain-RealSimEEFJoint-eef-relative)

## 2. Pre-training

To run the pre-training stage, use the following scripts:

```bash
# Stage 2 Pre-training
bash shell/pretrain-M1-240k-stage2.sh

# Pre-training
bash shell/pretrain-M1-240k.sh

```

## 3. Post-training

### LIBERO Benchmark

First, download the required LIBERO datasets:

* [Libero-10](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot)
* [Libero-Object](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot)
* [Libero-Goal](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot)
* [Libero-Spatial](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot)

Preprocess the data:
`python src/data_postprocessor/libero.py`

Run the post-training script:

```bash
bash shell/relative-post-libero-full-eef_relative-5shot.sh

```

### RoboCasa Benchmark

First, download the RoboCasa dataset:

* [RoboCasa Human Single](https://huggingface.co/datasets/BeingBeyond/robocasa_human_single_lerobot)

Preprocess the data:
`python src/data_postprocessor/robocasa_human.py`

Run the post-training script:

```bash
bash shell/relative-post-robocasa-full-eef_relative.sh

```

## 4. Evaluation

### LIBERO Evaluation

Ensure the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) environment is installed.

Run the evaluation script:

```bash
bash shell/eval-libero-relative.sh

```

### RoboCasa Evaluation

Ensure the [RoboCasa](https://github.com/robocasa/robocasa) environment is installed.

Run the evaluation script:

```bash
bash shell/eval-robocasa-relative.sh

```

## Acknowledgments

We thank the authors of the following projects for their contributions to the robotics and machine learning communities:

* **[BeingH0.5](https://github.com/BeingBeyond/Being-H):** VLA framework
* **[InternVL](https://github.com/OpenGVLab/InternVL):** Vision-Language model backbone
* **[Bagel](https://github.com/ByteDance-Seed/Bagel):** Training framework
* **[Qwen](https://github.com/QwenLM/Qwen):** Language model
* **[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO):** Benchmark for lifelong robot learning
* **[RoboCasa](https://github.com/robocasa/robocasa):** Large-scale simulation benchmark for everyday tasks