import torch
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os
import argparse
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
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_pth", required=True, type=str, help="Path to DINO .pth checkpoint")
    parser.add_argument("--output_dir", required=True, type=str, help="Directory to save the TensorFlow checkpoint")
    args = parser.parse_args()
    print(f"Loading PyTorch checkpoint from {args.checkpoint_pth}...")
    checkpoint = torch.load(args.checkpoint_pth, map_location="cpu", weights_only=False)
    
    # In DINO, evaluate 'teacher' or 'student'
    if 'teacher' in checkpoint:
        state_dict = checkpoint['teacher']
    elif 'student' in checkpoint:
        state_dict = checkpoint['student']
    else:
        state_dict = checkpoint
    # Remove DINO MultiCrop wrappers prefixes
    cleaned_dict = {}
    for k, v in state_dict.items():
        k = k.replace("module.", "").replace("backbone.", "")
        cleaned_dict[k] = v.numpy()
    print("Building TensorFlow ResNet18 model...")
    tf_model = build_resnet18()
    
    print("Mapping weights...")
    for layer in tf_model.layers:
        name = layer.name
        if isinstance(layer, layers.Conv2D):
            pt_name = name.replace('_', '.') + '.weight'
            if pt_name in cleaned_dict:
                pt_w = cleaned_dict[pt_name]
                tf_w = np.transpose(pt_w, (2, 3, 1, 0))  # (out, in, h, w) -> (h, w, in, out)
                if layer.use_bias:
                    pt_b = cleaned_dict[name.replace('_', '.') + '.bias']
                    layer.set_weights([tf_w, pt_b])
                else:
                    layer.set_weights([tf_w])
            else:
                print(f"Warning: {pt_name} not found in checkpoint.")
                
        elif isinstance(layer, layers.BatchNormalization):
            pt_prefix = name.replace('_', '.')
            if pt_prefix + '.weight' in cleaned_dict:
                gamma = cleaned_dict[pt_prefix + '.weight']
                beta = cleaned_dict[pt_prefix + '.bias']
                mean = cleaned_dict[pt_prefix + '.running_mean']
                var = cleaned_dict[pt_prefix + '.running_var']
                layer.set_weights([gamma, beta, mean, var])
            
        elif isinstance(layer, layers.Dense):
            if name == 'fc':
                pt_prefix = 'fc'
                if pt_prefix + '.weight' in cleaned_dict:
                    pt_w = cleaned_dict[pt_prefix + '.weight']
                    tf_w = np.transpose(pt_w, (1, 0))
                    pt_b = cleaned_dict[pt_prefix + '.bias']
                    layer.set_weights([tf_w, pt_b])
                else:
                    print("Dense (fc) not found in checkpoint. Normal for backbone-only checkpoints.")
    
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "checkpoint.ckpt")
    tf_model.save_weights(out_path)
    print(f"Successfully converted PyTorch checkpoint to TensorFlow! Saved to: {out_path}")
if __name__ == "__main__":
    main()
