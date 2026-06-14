# Self-Supervised Vision Transformers with DINO: Internship Project

This repository contains the codebase and scripts for running self-supervised pretraining using DINO, alongside linear evaluation and transfer learning benchmarks. 

This README specifically outlines the tasks, training configurations, and exact commands used to run the experiments on the server.

## Internship Task Overview

### 1. DINO Pretraining
**Goal:** Pretrain a ResNet18 backbone using DINO self-supervised learning, testing different batch sizes and tracking resource usage and training metrics.

**Training Parameters:**
- **Epochs:** 100
- **Backbone:** ResNet18
- **Batch Sizes:** 1024, 512, 256
- **Metrics Tracked:** 
  - `start_loss`
  - `end_loss`
  - `accuracy` (Linear Probe)
  - `total_time`
  - `gflops`
- **Checkpoints:** Saved periodically (e.g., every 5 epochs) during pretraining.

### 2. Transfer Learning (Linear Evaluation)
**Goal:** Evaluate the pretrained representations on downstream datasets by freezing the encoder and training only a linear classifier on top.

**Evaluation Configuration:**
- Freeze the pretrained encoder.
- Run the transfer learning evaluation script (`transfer.py` / `eval_linear.py`).
- **Metrics Tracked:**
  - `top-1 accuracy`
  - `top-5 accuracy`
  - `number of learnable parameters`
  - `gflops`

---

## Running the Code

Below are the commands used to run the pretraining and transfer learning benchmarks on the server.

### Part 1: DINO Pretraining

To run basic DINO pretraining with a ViT-Base architecture on the ImageNet-300 dataset:
```bash
torchrun --nproc_per_node=1 main_dino.py \
    --arch vit_base \
    --data_path /home/ub/NAS/datasets/imagenet_300/train
```

To run a quick test with 2 epochs and 1 warmup epoch:
```bash
torchrun --nproc_per_node=1 main_dino.py \
    --arch vit_base \
    --epochs 2 \
    --warmup_epochs 1 \
    --data_path /home/ub/NAS/datasets/imagenet_300/train
```

**Running the ResNet18 Benchmark Script:**
To automate the pretraining and linear evaluation for ResNet18 across batch sizes, use the provided shell script:
```bash
cd /path/to/dino

# Grant execution permission
chmod +x run_resnet18_benchmark.sh

# Or grant read, write, and execution permission
chmod 777 run_resnet18_benchmark.sh

# Run the benchmark
./run_resnet18_benchmark.sh
```

### Part 2: Linear Evaluation / Transfer Learning

To run linear evaluation on **CIFAR-10** using a pretrained ResNet18 checkpoint (trained with batch size 256):
```bash
torchrun --nproc_per_node=1 eval_linear.py \
    --arch resnet18 \
    --pretrained_weights /home/ub/interns_26/Rasa/DINO/dino/output_resnet_cifar/bs256/checkpoint.pth \
    --checkpoint_key teacher \
    --data_path /home/ub/interns_26/Rasa/DINO/dino/cifar10_imagefolder \
    --output_dir /home/ub/interns_26/Rasa/DINO/dino/output_resnet_cifar/bs256/linear_eval \
    --epochs 100 \
    --lr 0.001 \
    --batch_size_per_gpu 256 \
    --num_labels 10 \
    --num_workers 10
```

To run linear evaluation on **ImageNet-300** using a pretrained ResNet18 checkpoint:
```bash
torchrun --nproc_per_node=1 eval_linear.py \
    --arch resnet18 \
    --pretrained_weights /home/ub/interns_26/Rasa/DINO/dino/output_resnet18_imagenet_300/bs256/checkpoint.pth \
    --checkpoint_key teacher \
    --data_path /home/ub/NAS/datasets/imagenet_300 \
    --output_dir /home/ub/interns_26/Rasa/DINO/dino/output_resnet18_imagenet_300/bs256/linear_eval \
    --epochs 20 \
    --lr 0.001 \
    --batch_size_per_gpu 256 \
    --num_labels 1000 \
    --num_workers 10
```

### Part 3: Transfer Learning Pipelines (transfer.py)

To evaluate using the `transfer.py` and `run_table8_transfer.py` scripts (for complexity, parameters, and GFLOPs):

```bash
# Run orchestrator and log output
python run_table8_transfer.py > orchestrator_output.log 2>&1

# Run transfer learning on a specific GPU
CUDA_VISIBLE_DEVICES=1 python transfer.py
```

---

## Code Integrity
- Syntactic checks have been performed across the primary Python scripts (`transfer.py`, `eval_linear.py`, `main_dino.py`, `run.py`). No syntax errors were found, ensuring the files are ready for execution on your server.
