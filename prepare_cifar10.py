#!/usr/bin/env python3
"""
Download CIFAR-10 and save it in ImageFolder format for DINO training.

Creates the following structure:
    <output_dir>/
        train/
            airplane/
                00000.png
                00001.png
                ...
            automobile/
                ...
            ...
        val/
            airplane/
                00000.png
                ...
            ...

Usage:
    python prepare_cifar10.py --output_dir ./data/cifar10
"""

import os
import argparse
from PIL import Image
from torchvision import datasets


CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def save_as_imagefolder(dataset, output_dir, split_name):
    """Save a torchvision CIFAR10 dataset as ImageFolder structure."""
    split_dir = os.path.join(output_dir, split_name)

    # Create class subdirectories
    for class_name in CIFAR10_CLASSES:
        os.makedirs(os.path.join(split_dir, class_name), exist_ok=True)

    # Track per-class image count for unique filenames
    class_counts = {name: 0 for name in CIFAR10_CLASSES}

    total = len(dataset)
    for idx in range(total):
        img, label = dataset[idx]  # img is a PIL Image, label is int
        class_name = CIFAR10_CLASSES[label]
        img_idx = class_counts[class_name]
        filename = f"{img_idx:05d}.png"
        filepath = os.path.join(split_dir, class_name, filename)
        img.save(filepath)
        class_counts[class_name] += 1

        if (idx + 1) % 5000 == 0:
            print(f"  [{split_name}] Saved {idx + 1}/{total} images...")

    print(f"  [{split_name}] Done! {total} images saved.")
    for class_name in CIFAR10_CLASSES:
        print(f"    {class_name}: {class_counts[class_name]} images")


def main():
    parser = argparse.ArgumentParser(description='Download CIFAR-10 and save as ImageFolder')
    parser.add_argument('--output_dir', type=str, default='./data/cifar10',
                        help='Output directory for ImageFolder dataset')
    parser.add_argument('--download_dir', type=str, default='./data/cifar10_raw',
                        help='Temporary directory for torchvision download')
    args = parser.parse_args()

    # Check if already prepared
    train_dir = os.path.join(args.output_dir, 'train')
    val_dir = os.path.join(args.output_dir, 'val')
    if os.path.exists(train_dir) and os.path.exists(val_dir):
        train_count = sum(len(files) for _, _, files in os.walk(train_dir))
        val_count = sum(len(files) for _, _, files in os.walk(val_dir))
        if train_count >= 50000 and val_count >= 10000:
            print(f"CIFAR-10 ImageFolder already exists at {args.output_dir}")
            print(f"  Train images: {train_count}")
            print(f"  Val images:   {val_count}")
            print("Skipping download. Delete the directory to re-download.")
            return

    print("=" * 60)
    print("  CIFAR-10 Dataset Preparation")
    print("=" * 60)
    print(f"  Download dir: {args.download_dir}")
    print(f"  Output dir:   {args.output_dir}")
    print("=" * 60)
    print()

    # Download CIFAR-10 training set
    print("[1/4] Downloading CIFAR-10 training set...")
    train_dataset = datasets.CIFAR10(
        root=args.download_dir,
        train=True,
        download=True,
        transform=None  # Keep as PIL Images
    )

    # Download CIFAR-10 test set
    print("[2/4] Downloading CIFAR-10 test set...")
    test_dataset = datasets.CIFAR10(
        root=args.download_dir,
        train=False,
        download=True,
        transform=None
    )

    # Save training set as ImageFolder
    print(f"[3/4] Saving training set to {train_dir}...")
    save_as_imagefolder(train_dataset, args.output_dir, 'train')
    print()

    # Save test set as ImageFolder (as "val" for DINO evaluation scripts)
    print(f"[4/4] Saving test/val set to {val_dir}...")
    save_as_imagefolder(test_dataset, args.output_dir, 'val')
    print()

    print("=" * 60)
    print("  CIFAR-10 preparation complete!")
    print(f"  Train: {len(train_dataset)} images in {train_dir}")
    print(f"  Val:   {len(test_dataset)} images in {val_dir}")
    print(f"  Classes: {len(CIFAR10_CLASSES)} ({', '.join(CIFAR10_CLASSES)})")
    print("=" * 60)


if __name__ == '__main__':
    main()