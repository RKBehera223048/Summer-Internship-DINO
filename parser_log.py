import argparse
import re
import csv
import sys
import os
import glob
def parse_log_file(file_path, output_csv):
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} does not exist.")
        return False
    metrics_data = []
    current_epoch = None
    metric_keys = set()
    
    epoch_pattern = re.compile(r'Epoch\s+(\d+)/\d+')
    step_pattern = re.compile(r'(?:\[\d+m\s*)?(\d+)/(\d+)')
    metric_pattern = re.compile(r'-\s+([a-zA-Z0-9_]+):\s+([0-9\.eE+-]+)')
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        lines = re.split(r'[\r\n]+', content)
        
        for line in lines:
            epoch_match = epoch_pattern.search(line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
                continue
                
            if ' - ' in line:
                metrics_found = metric_pattern.findall(line)
                if metrics_found:
                    row_data = {}
                    if current_epoch is not None:
                        row_data['epoch'] = current_epoch
                        
                    step_match = step_pattern.search(line)
                    if step_match:
                        batch_step = int(step_match.group(1))
                        total_steps = int(step_match.group(2))
                        row_data['batch_step'] = batch_step
                        row_data['total_steps'] = total_steps
                        if current_epoch is not None:
                            row_data['global_step'] = (current_epoch - 1) * total_steps + batch_step
                    
                    for key, val in metrics_found:
                        row_data[key] = float(val)
                        metric_keys.add(key)
                        
                    metrics_data.append(row_data)
    if not metrics_data:
        print(f"No metrics found in {file_path}.")
        return False
    base_columns = []
    if 'global_step' in metrics_data[0] or any('global_step' in row for row in metrics_data):
        base_columns.append('global_step')
    if 'epoch' in metrics_data[0] or any('epoch' in row for row in metrics_data):
        base_columns.append('epoch')
    if 'batch_step' in metrics_data[0] or any('batch_step' in row for row in metrics_data):
        base_columns.append('batch_step')
    if 'total_steps' in metrics_data[0] or any('total_steps' in row for row in metrics_data):
        base_columns.append('total_steps')
        
    other_columns = sorted(list(metric_keys))
    if 'loss' in other_columns:
        other_columns.remove('loss')
        other_columns.insert(0, 'loss')
    if 'accuracy' in other_columns:
        other_columns.remove('accuracy')
        other_columns.insert(1, 'accuracy')
        
    fieldnames = base_columns + other_columns
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics_data:
            writer.writerow(row)
            
    print(f"Successfully extracted {len(metrics_data)} metric rows to {output_csv}")
    return True
def process_directory(directory, target_log_name="linear_eval_run.log", output_csv_name="matrix.csv"):
    # Walk through the directory and all subdirectories
    processed_count = 0
    for root, dirs, files in os.walk(directory):
        if target_log_name in files:
            log_path = os.path.join(root, target_log_name)
            csv_path = os.path.join(root, output_csv_name)
            print(f"\nProcessing {log_path}...")
            if parse_log_file(log_path, csv_path):
                processed_count += 1
                
    print(f"\nFinished! Processed {processed_count} files and generated '{output_csv_name}' in each respective folder.")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse training log file(s) and extract metrics to CSV.")
    parser.add_argument("input_path", help="Path to a specific .long/.log file, or a root directory to scan recursively.")
    parser.add_argument("--output", "-o", default="matrix.csv", help="If processing a single file, this is the output CSV name. If processing a directory, this is the name of the CSV file created in each folder (default: matrix.csv)")
    parser.add_argument("--log_name", default="linear_eval_run.log", help="When scanning a directory, look for log files with this specific name (default: linear_eval_run.log)")
    
    args = parser.parse_args()
    
    if os.path.isdir(args.input_path):
        print(f"Scanning directory '{args.input_path}' for '{args.log_name}' files...")
        process_directory(args.input_path, args.log_name, args.output)
    else:
        parse_log_file(args.input_path, args.output)


        