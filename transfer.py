# run_table8_transfer.py
import os
import csv
import subprocess
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras import models
# ============================================================
# CONFIG
# ============================================================
DATA_DIR = "/home/ub/NAS/datasets"
BACKBONE = "resnet18"
LINEAR_BATCH_SIZE = 128
FINETUNE_BATCH_SIZE = 128
LINEAR_EPOCHS = 20
FINETUNE_EPOCHS = 20
LINEAR_LR = 0.01
FINETUNE_LR = 0.001
OPTIMIZER = "momentum"
# ============================================================
# PRETRAINED CHECKPOINTS
# ============================================================
METHODS = {
    # "dino_resnet_cifar_10_256": {
    #     "checkpoint": "/home/ub/interns_26/Rasa/DINO/dino/output_resnet_cifar_10/bs256/checkpoint.pth",
    # },
    # "dino_resnet_cifar_10_512": {
    #     "checkpoint": "/home/ub/interns_26/Rasa/DINO/dino/output_resnet_cifar_10/bs512/checkpoint.pth",
    # },
    "dino_resnet18_imagenet_300_256": {
        "checkpoint": "/home/ub/interns_26/Rasa/DINO/dino/output_resnet18_imagenet_300/bs256/checkpoint.pth",
    },
    # Keep the original one commented out as example, or just use the requested ones
    # "ot": {
    #     "checkpoint": "./runs/imagenet_subset/b256/wasserstein__ot_displacement_pretrain/ckpt-23437",
    # },
}
# ============================================================
# DATASETS
# ============================================================
DATASETS = {
    "cifar10": {
        "tfds_name": "cifar10",
        "image_size": 32,
        "train_split": "train",
        "eval_split": "test",
        "num_classes": 10,
    },
    "cifar100": {
        "tfds_name": "cifar100",
        "image_size": 32,
        "train_split": "train",
        "eval_split": "test",
        "num_classes": 100,
    },
    "stl10": {
        "tfds_name": "stl10",
        "image_size": 96,
        "train_split": "train",
        "eval_split": "test",
        "num_classes": 10,
    },
    "food101": {
        "tfds_name": "food101",
        "image_size": 128,
        "train_split": "train",
        "eval_split": "validation",
        "num_classes": 101,
    },
    # "sun397": {
    #     "tfds_name": "sun397",
    #     "image_size": 128,
    #     "train_split": "train",
    #     "eval_split": "test",
    #     "num_classes": 397,
    # },
    "dtd": {
        "tfds_name": "dtd",
        "image_size": 128,
        "train_split": "train",
        "eval_split": "test",
        "num_classes": 47,
    },
    "oxford_iiit_pet": {
        "tfds_name": "oxford_iiit_pet",
        "image_size": 128,
        "train_split": "train",
        "eval_split": "test",
        "num_classes": 37,
    },
    "oxford_flowers102": {
        "tfds_name": "oxford_flowers102",
        "image_size": 128,
        "train_split": "train",
        "eval_split": "test",
        "num_classes": 102,
    },
    "caltech101": {
        "tfds_name": "caltech101",
        "image_size": 128,
        "train_split": "train",
        "eval_split": "test",
        "num_classes": 101,
    },
    "svhn_cropped": {
        "tfds_name": "svhn_cropped",
        "image_size": 32,
        "train_split": "train",
        "eval_split": "test",
        "num_classes": 10,
    },
    # "imagenet_300": {
    #     "tfds_name": "imagenet_300",
    #     "image_size": 224,
    #     "train_split": "train",
    #     "eval_split": "test",
    #     "num_classes": 1000,
    # },
}
# ============================================================
# BUILD MODEL FOR FLOPS ESTIMATION
# ============================================================
def build_resnet18(num_classes, image_size):
    """
    Lightweight ResNet18 approximation for FLOPs counting.
    """
    inputs = layers.Input(shape=(image_size, image_size, 3))
    x = layers.Conv2D(64, 7, strides=2, padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool2D(3, strides=2, padding="same")(x)
    filters = [64, 128, 256, 512]
    for f in filters:
        x = layers.Conv2D(f, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(f, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(num_classes)(x)
    model = models.Model(inputs, outputs)
    return model
# ============================================================
# FLOPS
# ============================================================
def get_flops(model):
    """
    Compute FLOPs using TF profiler.
    """
    concrete = tf.function(
        lambda inputs: model(inputs)
    ).get_concrete_function(
        tf.TensorSpec(
            [1] + list(model.inputs[0].shape[1:]),
            model.inputs[0].dtype
        )
    )
    frozen_func = convert_to_constants(concrete)
    graph_def = frozen_func.graph.as_graph_def()
    with tf.Graph().as_default() as graph:
        tf.graph_util.import_graph_def(graph_def, name='')
        run_meta = tf.compat.v1.RunMetadata()
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        flops = tf.compat.v1.profiler.profile(
            graph=graph,
            run_meta=run_meta,
            cmd='op',
            options=opts
        )
    return flops.total_float_ops
def convert_to_constants(concrete_func):
    from tensorflow.python.framework.convert_to_constants import (
        convert_variables_to_constants_v2
    )
    return convert_variables_to_constants_v2(concrete_func)
# ============================================================
# SAVE METRICS
# ============================================================
def save_flops_metrics(
    save_path,
    method_name,
    dataset_name,
    mode,
    model,
    image_size,
):
    """
    Save FLOPs/GFLOPs/params to CSV.
    """
    total_params = model.count_params()
    trainable_params = sum(
        [tf.size(v).numpy() for v in model.trainable_variables]
    )
    flops = get_flops(model)
    gflops = flops / 1e9
    csv_path = os.path.join(save_path, "model_complexity.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method",
            "dataset",
            "mode",
            "backbone",
            "image_size",
            "params",
            "trainable_params",
            "flops",
            "gflops",
        ])
        writer.writerow([
            method_name,
            dataset_name,
            mode,
            BACKBONE,
            image_size,
            total_params,
            trainable_params,
            flops,
            gflops,
        ])
    print("\nSaved FLOPs metrics:", csv_path)
    print("\nModel Complexity")
    print("--------------------------")
    print("Params:           ", total_params)
    print("Trainable Params: ", trainable_params)
    print("FLOPs:            ", flops)
    print("GFLOPs:           ", gflops)
# ============================================================
# RUN COMMAND
# ============================================================
def run_command(cmd, log_file=None):
    print("\n" + "=" * 90)
    print("Running:")
    print(" ".join(cmd))
    if log_file:
        print(f"Logging output to: {log_file}")
    print("=" * 90 + "\n")
    if log_file:
        with open(log_file, "w") as f:
            f.write("=" * 90 + "\n")
            f.write("Running:\n")
            f.write(" ".join(cmd) + "\n")
            f.write("=" * 90 + "\n\n")
            
            # Using Popen to stream output to both console and log file
            process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            for line in process.stdout:
                print(line, end="")
                f.write(line)
            
            process.wait()
            if process.returncode != 0:
                raise subprocess.CalledProcessError(process.returncode, cmd)
    else:
        subprocess.run(cmd, check=True)
# ============================================================
# LINEAR EVAL
# ============================================================
def run_linear_eval(method_name, checkpoint_path, dataset_key, dataset_info):
    model_dir = (
        f"./runs/table8/{method_name}/{dataset_key}_linear_eval"
    )
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    # --------------------------------------------------------
    # FLOPs
    # --------------------------------------------------------
    model = build_resnet18(
        num_classes=dataset_info["num_classes"],
        image_size=dataset_info["image_size"],
    )
    save_flops_metrics(
        save_path=model_dir,
        method_name=method_name,
        dataset_name=dataset_key,
        mode="linear_eval",
        model=model,
        image_size=dataset_info["image_size"],
    )
    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------
    cmd = [
        "python",
        "run.py",
        "--train_mode=finetune",
        "--fine_tune_after_block=4",
        f"--backbone={BACKBONE}",
        f"--dataset={dataset_info['tfds_name']}",
        f"--data_dir={DATA_DIR}",
        f"--image_size={dataset_info['image_size']}",
        f"--train_split={dataset_info['train_split']}",
        f"--eval_split={dataset_info['eval_split']}",
        f"--train_batch_size={LINEAR_BATCH_SIZE}",
        f"--train_epochs={LINEAR_EPOCHS}",
        f"--optimizer={OPTIMIZER}",
        f"--learning_rate={LINEAR_LR}",
        f"--checkpoint_path={checkpoint_path}",
        f"--model_dir={model_dir}",
    ]
    log_file_path = os.path.join(model_dir, "linear_eval_run.log")
    run_command(cmd, log_file=log_file_path)
# ============================================================
# FULL FINETUNE
# ============================================================
def run_full_finetune(method_name, checkpoint_path, dataset_key, dataset_info):
    model_dir = (
        f"./runs/table8/{method_name}/{dataset_key}_full_finetune"
    )
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    # --------------------------------------------------------
    # FLOPs
    # --------------------------------------------------------
    model = build_resnet18(
        num_classes=dataset_info["num_classes"],
        image_size=dataset_info["image_size"],
    )
    save_flops_metrics(
        save_path=model_dir,
        method_name=method_name,
        dataset_name=dataset_key,
        mode="full_finetune",
        model=model,
        image_size=dataset_info["image_size"],
    )
    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------
    cmd = [
        "python",
        "run.py",
        "--train_mode=finetune",
        "--fine_tune_after_block=-1",
        f"--backbone={BACKBONE}",
        f"--dataset={dataset_info['tfds_name']}",
        f"--data_dir={DATA_DIR}",
        f"--image_size={dataset_info['image_size']}",
        f"--train_split={dataset_info['train_split']}",
        f"--eval_split={dataset_info['eval_split']}",
        f"--train_batch_size={FINETUNE_BATCH_SIZE}",
        f"--train_epochs={FINETUNE_EPOCHS}",
        f"--optimizer={OPTIMIZER}",
        f"--learning_rate={FINETUNE_LR}",
        f"--checkpoint_path={checkpoint_path}",
        f"--model_dir={model_dir}",
    ]
    log_file_path = os.path.join(model_dir, "full_finetune_run.log")
    run_command(cmd, log_file=log_file_path)
# ============================================================
# MAIN
# ============================================================
def main():
    print("\nStarting Table-8 Transfer Learning Runs")
    for method_name, method_info in METHODS.items():
        checkpoint_path = method_info["checkpoint"]
        # Support both standard checkpoints (with .index) and raw weight files (e.g., .pth or .h5)
        if not (os.path.exists(checkpoint_path) or os.path.exists(checkpoint_path + ".index")):
            print("\nCheckpoint missing:", checkpoint_path)
            continue
        for dataset_key, dataset_info in DATASETS.items():
            # ------------------------------------------------
            # LINEAR EVAL
            # ------------------------------------------------
            run_linear_eval(
                method_name=method_name,
                checkpoint_path=checkpoint_path,
                dataset_key=dataset_key,
                dataset_info=dataset_info,
            )
            # ------------------------------------------------
            # FULL FINETUNE
            # ------------------------------------------------
            # run_full_finetune(
            #     method_name=method_name,
            #     checkpoint_path=checkpoint_path,
            #     dataset_key=dataset_key,
            #     dataset_info=dataset_info,
            # )
    print("\nAll transfer-learning runs completed.")
if __name__ == "__main__":
    main()