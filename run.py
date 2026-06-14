import os
import argparse
import csv
import tensorflow as tf
from tensorflow.keras import layers, models
import tensorflow_datasets as tfds
import numpy as np

# Enable memory growth for GPUs to prevent aggressive pre-allocation OOMs
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# ==============================================================================
# Custom Callback for Step-Level CSV Logging
# ==============================================================================
class StepMetricsCSVLogger(tf.keras.callbacks.Callback):
    def __init__(self, filename, log_freq=100):
        super().__init__()
        self.filename = filename
        self.log_freq = log_freq
        self.step = 0
        
        # Initialize the CSV file and write the header row
        with open(self.filename, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'loss', 'supervised_top1_accuracy', 'supervised_top5_accuracy', 'learning_rate'])

    def on_train_batch_end(self, batch, logs=None):
        self.step += 1
        
        # Log at step 1, and then every 'log_freq' steps
        if self.step == 1 or self.step % self.log_freq == 0:
            self._log_metrics(logs)

    def on_epoch_end(self, epoch, logs=None):
        # Ensure the final step of the epoch is logged if it didn't hit the log_freq exactly
        if self.step % self.log_freq != 0:
             self._log_metrics(logs)

    def _log_metrics(self, logs):
        logs = logs or {}
        loss = logs.get('loss', 0.0)
        top1 = logs.get('supervised_top1_accuracy', 0.0)
        top5 = logs.get('supervised_top5_accuracy', 0.0)
        
        # Extract the current learning rate
        lr = self.model.optimizer.learning_rate
        if isinstance(lr, tf.keras.optimizers.schedules.LearningRateSchedule):
            lr_val = lr(self.step).numpy()
        else:
            lr_val = lr.numpy() if hasattr(lr, 'numpy') else float(lr)

        # Append the row to the CSV
        with open(self.filename, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([self.step, loss, top1, top5, lr_val])


# ==============================================================================
# Model Definition
# ==============================================================================
def pt_pad_conv2d(x, filters, kernel_size, strides, use_bias=False, name=None):
    if strides > 1:
        pad = kernel_size // 2
        x = layers.ZeroPadding2D(padding=((pad, pad), (pad, pad)), name=name + '_pad')(x)
        padding = 'valid'
    else:
        padding = 'same'
    return layers.Conv2D(filters, kernel_size, strides=strides, padding=padding, use_bias=use_bias, name=name)(x)

def BasicBlock(x, filters, strides=1, name=''):
    shortcut = x
    x = pt_pad_conv2d(x, filters, 3, strides=strides, use_bias=False, name=name + '_conv1')
    x = layers.BatchNormalization(epsilon=1e-5, name=name + '_bn1')(x)
    x = layers.Activation('relu', name=name + '_relu1')(x)
    x = pt_pad_conv2d(x, filters, 3, strides=1, use_bias=False, name=name + '_conv2')
    x = layers.BatchNormalization(epsilon=1e-5, name=name + '_bn2')(x)
    
    if strides != 1 or shortcut.shape[-1] != filters:
        shortcut = pt_pad_conv2d(shortcut, filters, 1, strides=strides, use_bias=False, name=name + '_downsample_0')
        shortcut = layers.BatchNormalization(epsilon=1e-5, name=name + '_downsample_1')(shortcut)
        
    x = layers.Add(name=name + '_add')([x, shortcut])
    x = layers.Activation('relu', name=name + '_relu2')(x)
    return x

def build_resnet18(input_shape=(None, None, 3), num_classes=1000):
    inputs = layers.Input(shape=input_shape)
    x = pt_pad_conv2d(inputs, 64, 7, strides=2, use_bias=False, name='conv1')
    x = layers.BatchNormalization(epsilon=1e-5, name='bn1')(x)
    x = layers.Activation('relu', name='relu1')(x)
    
    x = layers.ZeroPadding2D(padding=((1, 1), (1, 1)), name='maxpool_pad')(x)
    x = layers.MaxPooling2D(3, strides=2, padding='valid', name='maxpool')(x)
    
    x = BasicBlock(x, 64, strides=1, name='layer1_0')
    x = BasicBlock(x, 64, strides=1, name='layer1_1')
    x = BasicBlock(x, 128, strides=2, name='layer2_0')
    x = BasicBlock(x, 128, strides=1, name='layer2_1')
    x = BasicBlock(x, 256, strides=2, name='layer3_0')
    x = BasicBlock(x, 256, strides=1, name='layer3_1')
    x = BasicBlock(x, 512, strides=2, name='layer4_0')
    x = BasicBlock(x, 512, strides=1, name='layer4_1')
    
    x = layers.GlobalAveragePooling2D(name='avgpool')(x)
    outputs = layers.Dense(num_classes, name='fc')(x)
    return models.Model(inputs, outputs, name='resnet18')

# ==============================================================================
# PyTorch Checkpoint Loading Logic
# ==============================================================================
def load_pytorch_checkpoint(tf_model, pth_path):
    print(f"Detected PyTorch checkpoint (.pth). Auto-converting in memory...")
    try:
        import torch
    except ImportError:
        raise ImportError("PyTorch must be installed to load a .pth checkpoint directly.")
        
    checkpoint = torch.load(pth_path, map_location="cpu", weights_only=False)
    if 'teacher' in checkpoint:
        state_dict = checkpoint['teacher']
    elif 'student' in checkpoint:
        state_dict = checkpoint['student']
    else:
        state_dict = checkpoint
        
    cleaned_dict = {}
    for k, v in state_dict.items():
        k = k.replace("module.", "").replace("backbone.", "")
        cleaned_dict[k] = v.numpy()
        
    for layer in tf_model.layers:
        name = layer.name
        if isinstance(layer, layers.Conv2D):
            pt_name = name.replace('_', '.') + '.weight'
            if pt_name in cleaned_dict:
                tf_w = np.transpose(cleaned_dict[pt_name], (2, 3, 1, 0))
                if layer.use_bias:
                    layer.set_weights([tf_w, cleaned_dict[name.replace('_', '.') + '.bias']])
                else:
                    layer.set_weights([tf_w])
        elif isinstance(layer, layers.BatchNormalization):
            pt_prefix = name.replace('_', '.')
            if pt_prefix + '.weight' in cleaned_dict:
                layer.set_weights([
                    cleaned_dict[pt_prefix + '.weight'],
                    cleaned_dict[pt_prefix + '.bias'],
                    cleaned_dict[pt_prefix + '.running_mean'],
                    cleaned_dict[pt_prefix + '.running_var']
                ])
    print("In-memory PyTorch weights mapped successfully!")

# ==============================================================================
# Data Pipeline
# ==============================================================================
def preprocess_image(image, label, image_size, is_training):
    image = tf.image.resize(image, [image_size, image_size])
    if is_training:
        image = tf.image.random_flip_left_right(image)
        # Random resized crop could be added here for better results
    
    image = tf.cast(image, tf.float32) / 255.0
    # ImageNet normalization
    mean = tf.constant([0.485, 0.456, 0.406])
    std = tf.constant([0.229, 0.224, 0.225])
    image = (image - mean) / std
    return image, label

# ==============================================================================
# Main Execution
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_mode", default="finetune", type=str)
    parser.add_argument("--fine_tune_after_block", default=4, type=int)
    parser.add_argument("--backbone", default="resnet18", type=str)
    parser.add_argument("--dataset", required=True, type=str)
    parser.add_argument("--data_dir", required=True, type=str)
    parser.add_argument("--image_size", default=32, type=int)
    parser.add_argument("--train_split", default="train", type=str)
    parser.add_argument("--eval_split", default="test", type=str)
    parser.add_argument("--train_batch_size", default=128, type=int)
    parser.add_argument("--train_epochs", default=20, type=int)
    parser.add_argument("--optimizer", default="momentum", type=str)
    parser.add_argument("--learning_rate", default=0.01, type=float)
    parser.add_argument("--checkpoint_path", required=True, type=str)
    parser.add_argument("--model_dir", required=True, type=str)
    args = parser.parse_args()
    
    os.makedirs(args.model_dir, exist_ok=True)
    
    # 1. Load Data
    print(f"Loading dataset {args.dataset} from {args.data_dir}...")
    try:
        dataset_builder = tfds.builder(args.dataset, data_dir=args.data_dir)
        # Ensure it's prepared (will use existing tfrecords if present)
        dataset_builder.download_and_prepare()
    except Exception as e:
        if "not found" in str(e).lower() or "DatasetNotFoundError" in str(type(e)):
            print(f"Dataset {args.dataset} not found in registered TFDS. Trying to load as ImageFolder...")
            dataset_path = os.path.join(args.data_dir, args.dataset)
            dataset_builder = tfds.ImageFolder(dataset_path)
            
            # Since ImageFolder uses physical folder names as splits (e.g. 'train', 'val')
            # we need to fallback if 'test' split is requested but doesn't exist
            if args.eval_split not in dataset_builder.info.splits:
                if args.eval_split == 'test' and 'val' in dataset_builder.info.splits:
                    print(f"Warning: split '{args.eval_split}' not found. Falling back to 'val'.")
                    args.eval_split = 'val'
        else:
            raise e
    
    train_ds = dataset_builder.as_dataset(split=args.train_split)
    eval_ds = dataset_builder.as_dataset(split=args.eval_split)
    
    def extract_supervised(features):
        return features['image'], features['label']
        
    train_ds = train_ds.map(extract_supervised, num_parallel_calls=tf.data.AUTOTUNE)
    eval_ds = eval_ds.map(extract_supervised, num_parallel_calls=tf.data.AUTOTUNE)
    num_classes = dataset_builder.info.features['label'].num_classes
    
    train_ds = train_ds.map(lambda x, y: preprocess_image(x, y, args.image_size, True), num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.shuffle(10000).batch(args.train_batch_size).prefetch(tf.data.AUTOTUNE)
    
    eval_ds = eval_ds.map(lambda x, y: preprocess_image(x, y, args.image_size, False), num_parallel_calls=tf.data.AUTOTUNE)
    eval_ds = eval_ds.batch(args.train_batch_size).prefetch(tf.data.AUTOTUNE)
    
    # 2. Build Model
    print("Building model...")
    if args.backbone != "resnet18":
        raise ValueError("Only resnet18 is implemented in this script.")
        
    model = build_resnet18(input_shape=(args.image_size, args.image_size, 3), num_classes=num_classes)
    
    # 3. Load Checkpoint
    if args.checkpoint_path.endswith('.pth'):
        load_pytorch_checkpoint(model, args.checkpoint_path)
    else:
        print(f"Loading TensorFlow checkpoint from {args.checkpoint_path}...")
        model.load_weights(args.checkpoint_path).expect_partial()
        
    # 4. Handle Linear Evaluation logic
    if args.fine_tune_after_block == 4:
        print("Linear Evaluation Mode: Freezing backbone layers...")
        for layer in model.layers:
            if layer.name != 'fc':
                layer.trainable = False
                
    # 5. Compile and Train
    if args.optimizer == "momentum":
        optimizer = tf.keras.optimizers.SGD(learning_rate=args.learning_rate, momentum=0.9)
    else:
        optimizer = tf.keras.optimizers.Adam(learning_rate=args.learning_rate)
        
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=1, name='supervised_top1_accuracy'),
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='supervised_top5_accuracy')
        ]
    )
    
    # Define CSV file path dynamically based on model_dir
    csv_file_path = os.path.join(args.model_dir, "train_metrics.csv")
    
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(args.model_dir, "best_model.weights.h5"), 
            save_best_only=True, 
            save_weights_only=True
        ),
        StepMetricsCSVLogger(filename=csv_file_path, log_freq=100)
    ]
    
    print("Starting training...")
    model.fit(
        train_ds, 
        validation_data=eval_ds, 
        epochs=args.train_epochs, 
        callbacks=callbacks
    )
    
    print(f"Training complete! Best weights saved to {args.model_dir}/best_model.weights.h5")
    print(f"Metrics saved to {csv_file_path}")

if __name__ == "__main__":
    main()