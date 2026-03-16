import os
import yaml
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error
)

from models import MultiTaskMobileNetV3, MultiTaskMobileNetV2, MultiTaskMobileNetV3Large
from datasets import MultiTaskCSVDatasetInference as MultiTaskCSVDataset
from utils import CenterCropHalf, plot_prediction_distribution

no_js_script = True

def load_model_from_config(config, device):
    """
    Instantiates a model architecture based on the provided config file.
    This function is adapted from the get_model function in train.py.
    """
    model_name = config['model']['name']
    mode = config['training']['mode']
    output_type = config['model']['output_type']
    num_classes_map = config['model']['num_classes']

    print(f"Loading model architecture: {model_name} (Mode: {mode}, Type: {output_type})")

    if mode == 'multi_task':
        model_kwargs = {
            'num_classes_blur': num_classes_map['blur'],
            'num_classes_noise': num_classes_map['noise'],
            'num_classes_exposure': num_classes_map['exposure'],
            'output_type': output_type
        }
        
        tasks_to_train = config['training'].get('tasks_to_train', ['blur', 'noise', 'exposure'])
        if model_name == 'MultiTaskMobileNetV3':
            model_kwargs['tasks_to_train'] = tasks_to_train

        if model_name == 'MultiTaskMobileNetV3':
            model = MultiTaskMobileNetV3(**model_kwargs)
        elif model_name == 'MultiTaskMobileNetV2':
            model = MultiTaskMobileNetV2(**model_kwargs)
        elif model_name == 'MultiTaskMobileNetV3Large':
            model = MultiTaskMobileNetV3Large(**model_kwargs)
        else:
            raise ValueError(f"Unsupported multi-task model: {model_name}")
    else:  # single_task
        task = config['training']['task_name']
        output_features = 1 if output_type == 'regressor' else num_classes_map[task]
        
        if model_name == 'mobilenet_v3_small':
            model = models.mobilenet_v3_small(weights=None)
            model.classifier[3] = nn.Linear(model.classifier[3].in_features, output_features)
        elif model_name == 'mobilenet_v3_large':
            model = models.mobilenet_v3_large(weights=None)
            model.classifier[3] = nn.Linear(model.classifier[3].in_features, output_features)
        elif model_name == 'mobilenet_v2':
            model = models.mobilenet_v2(weights=None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, output_features)
        else:
            raise ValueError(f"Unsupported single-task model: {model_name}")

    return model.to(device)

def get_validation_dataloader_from_split(config, image_folder, csv_path, batch_size, data_transform):
    """
    Recreates the train/val split from train.py to get the exact validation set,
    respecting the 'custom_split' flag in the training config.
    """
    df = pd.read_csv(csv_path)
    df = df[~df["dataset"].isin(["private", ])].copy()

    if config['training'].get('custom_split', False):
        print("Recreating CUSTOM split from 'test_split' column to get validation set.")
        if 'test_split' not in df.columns:
            raise ValueError("Custom split is enabled in config, but 'test_split' column not found in CSV.")
        df['test_split'] = df['test_split'].astype(bool)
        val_df = df[df['test_split'] == True].reset_index(drop=True)
    else:
        print("Recreating RANDOM split to get validation set (using random_state=42).")
        train_df = df.sample(frac=config['training']['train_split_ratio'], random_state=42)
        val_df = df.drop(train_df.index).reset_index(drop=True)

    if config['training']['mode'] == 'single_task':
        tasks = [config['training']['task_name']]
    else:
        tasks = config['training'].get('tasks_to_train', list(config['model']['num_classes'].keys()))

    print(f"Found {len(val_df)} samples in the validation set for tasks: {tasks}")

    val_dataset = MultiTaskCSVDataset(
        df=val_df,
        image_folder=image_folder,
        label_maps=config['dataset']['label_maps'],
        tasks=tasks,
        transform=data_transform,
        output_type=config['model']['output_type'],
        use_corners_crop=config.get('training', {}).get('use_corners_crop', False)
    )
    
    dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=config.get('num_workers', 4))
    
    return dataloader, val_dataset.class_names, val_df

def print_summary(metrics_data, class_names_map, output_type, title="PERFORMANCE METRICS SUMMARY"):
    """Prints a formatted summary of performance metrics for all tasks."""
    print("\n" + "="*80)
    print(f" {title} ".center(80, "="))
    print("="*80)
    
    CORRECT_RANGE_THRESHOLD = 0.5
    
    for task, data in metrics_data.items():
        labels = data['labels']
        preds = data['preds']
        
        if not labels:
            print(f"\n--- No labeled data found for '{task.capitalize()}' task. Skipping metrics. ---")
            continue
            
        print(f"\n--- Metrics for '{task.capitalize()}' Task ({len(labels)} samples) ---")
        
        if output_type == 'classifier':
            task_class_names = class_names_map[task]
            accuracy = accuracy_score(labels, preds)
            print(f"\nOverall Accuracy: {accuracy:.4f}")
            print("\nClassification Report:")
            report = classification_report(labels, preds, target_names=task_class_names, labels=range(len(task_class_names)), zero_division=0)
            print(report)
            print("Confusion Matrix:")
            cm = confusion_matrix(labels, preds, labels=range(len(task_class_names)))
            
            header = "True\\Pred |" + "".join([f" {name[:8]:<8} |" for name in task_class_names])
            print(header)
            print("-" * len(header))
            for i, row in enumerate(cm):
                row_str = f"{task_class_names[i][:8]:<8} |" + "".join([f" {str(val):<8} |" for val in row])
                print(row_str)
        else: # regressor
            labels, preds = np.array(labels), np.array(preds)
            mae = mean_absolute_error(labels, preds)
            mse = mean_squared_error(labels, preds)
            abs_errors = np.abs(preds - labels)
            error_std = np.std(abs_errors)
            in_range_count = np.sum(abs_errors <= CORRECT_RANGE_THRESHOLD)
            total_count = len(labels)
            in_range_percentage = (in_range_count / total_count) * 100 if total_count > 0 else 0

            print(f"\nMean Absolute Error (MAE): {mae:.4f}")
            print(f"Mean Squared Error (MSE):  {mse:.4f}")
            print(f"Error Standard Deviation:  {error_std:.4f}")
            print(f"% Predictions within +/- {CORRECT_RANGE_THRESHOLD}: {in_range_percentage:.2f}% ({in_range_count}/{total_count})")
            
            # --- NEW METRIC: Out-of-Range Error Analysis ---
            print("\n--- Out-of-Range Error Analysis (for predictions with error > 0.5) ---")
            wrong_indices = np.where(abs_errors > CORRECT_RANGE_THRESHOLD)[0]
            if len(wrong_indices) > 0:
                out_of_range_errors = abs_errors[wrong_indices]
                # Calculate distance from the edge of the correct range
                out_of_range_distances = out_of_range_errors - CORRECT_RANGE_THRESHOLD
                mean_dist = np.mean(out_of_range_distances)
                std_dist = np.std(out_of_range_distances)
                print(f"Number of wrong predictions: {len(wrong_indices)}")
                print(f"Mean distance from correct range: {mean_dist:.4f}")
                print(f"Std dev of distance from correct range: {std_dist:.4f}")
            else:
                print("All predictions were within the +/- 0.5 range. No out-of-range errors.")

    print("\n" + "="*80)

def generate_and_save_plots(metrics_data, image_folder, output_type, file_context_name, output_dir='.'):
    """Generates and saves interactive distribution plots for regression tasks."""
    if output_type != 'regressor':
        return

    print("\nGenerating and saving interactive plots for regression tasks...")

    click_js_script = """
        <script>
            var plot_div = document.getElementsByClassName('plotly-graph-div')[0];
            plot_div.on('plotly_click', function(data){
                if(data.points.length > 0) {
                    var point = data.points[0];
                    if(point.customdata && point.customdata.length > 0 && point.customdata[0]) {
                        var url = point.customdata[0];
                        window.open(url, '_blank');
                    }
                }
            });
        </script>
    """
    if no_js_script:
        click_js_script = ""

    for task, data in metrics_data.items():
        if not data['labels']: continue

        print(f"  - Generating distribution plot for '{task}' task...")
        
        image_paths = [os.path.join(image_folder, fname).replace(os_sep, '/') for fname in data['filenames']]
        
        fig = plot_prediction_distribution(
            y_true=data['labels'],
            y_pred=data['preds'],
            filenames=data['filenames'],
            image_paths=image_paths,
            title=f'Prediction Distribution for {task.capitalize()} ({file_context_name})'
        )

        output_filename = f'distribution_plot_{file_context_name}_{task}.html'
        output_filepath = os.path.join(output_dir, output_filename)
        
        html_content = fig.to_html(full_html=False, include_plotlyjs='cdn')
        full_html = f"""
        <html><head><title>Distribution Plot: {task.capitalize()}</title></head>
        <body>{html_content}{click_js_script}</body></html>"""

        with open(output_filepath, 'w', encoding='utf-8') as f:
            f.write(full_html)
        
        print(f"    -> Interactive plot saved to {output_filepath}")


def filter_metrics_by_filenames(all_metrics, filenames_to_keep):
    """Filters a metrics dictionary to only include specified filenames."""
    filenames_set = set(filenames_to_keep)
    filtered_metrics = {task: {'preds': [], 'labels': [], 'filenames': []} for task in all_metrics}
    for task, data in all_metrics.items():
        if not data.get('filenames'): continue
        for i, fname in enumerate(data['filenames']):
            if fname in filenames_set:
                filtered_metrics[task]['preds'].append(data['preds'][i])
                filtered_metrics[task]['labels'].append(data['labels'][i])
                filtered_metrics[task]['filenames'].append(fname)
    return filtered_metrics


def run_inference(args):
    """Main function to run the inference process."""
    config_name = os.path.splitext(os.path.basename(args.config))[0]
    output_dir = os.path.dirname(args.output_csv) if args.output_csv else '.'
    os.makedirs(output_dir, exist_ok=True)
    
    with open(args.config, 'r') as file:
        config = yaml.safe_load(file)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    csv_path = args.csv_path or config['csv_file']
    image_folder = args.image_folder or config['data_dir']
    
    print("\n--- Data Configuration ---\n" + f"Using CSV file: {csv_path}\n" + f"Using image folder: {image_folder}\n" + "--------------------------\n")

    input_size = config['model']['input_size']
    val_transforms_list = [transforms.Resize((input_size, input_size)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    if config['training']['transforms']['center_crop']:
        val_transforms_list.insert(0, CenterCropHalf())
    data_transform = transforms.Compose(val_transforms_list)
    
    mode = config['training']['mode']
    output_type = config['model']['output_type']
    tasks = [config['training']['task_name']] if mode == 'single_task' else config['training'].get('tasks_to_train', list(config['model']['num_classes'].keys()))

    def create_dataloader(df):
        dataset = MultiTaskCSVDataset(
            df=df, image_folder=image_folder, label_maps=config['dataset']['label_maps'],
            tasks=tasks, transform=data_transform, output_type=output_type,
            use_corners_crop=config.get('training', {}).get('use_corners_crop', False)
        )
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=config.get('num_workers', 4)), dataset.class_names

    if args.private:
        print("Running inference on ALL 'private' images.")
        main_df = pd.read_csv(csv_path)
        inference_df = main_df[main_df["dataset"] == "private"].copy()
        dataloader, class_names_map = create_dataloader(inference_df)
    elif args.use_full_csv:
        print("Running inference on the full CSV provided (no filtering).")
        inference_df = pd.read_csv(csv_path)
        dataloader, class_names_map = create_dataloader(inference_df)
    elif args.use_train_val_split:
        print("Running inference on the validation set defined by the training configuration.")
        dataloader, class_names_map, inference_df = get_validation_dataloader_from_split(
            config, image_folder, csv_path, args.batch_size, data_transform
        )
    else:
        print("Using standard inference logic on 'specimen' dataset.")
        main_df = pd.read_csv(csv_path)
        inference_df = main_df[main_df["dataset"] == "specimen"].copy()
        dataloader, class_names_map = create_dataloader(inference_df)

    if len(inference_df) == 0:
        print("No samples found for inference. Exiting.")
        return

    model = load_model_from_config(config, DEVICE)
    model.load_state_dict(torch.load(args.model_path, map_location=DEVICE))
    model.eval()

    all_metrics_data = {task: {'preds': [], 'labels': [], 'filenames': []} for task in tasks}
    results_list = []
    
    print(f"\nRunning inference on {len(inference_df)} images...")
    with torch.no_grad():
        for inputs, labels_dict, filenames in tqdm(dataloader, desc="Predicting"):
            if not filenames: continue
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            if mode == 'single_task': outputs = {tasks[0]: outputs}

            for i in range(len(filenames)):
                record = {'filename': filenames[i]}
                for task in tasks:
                    if task not in outputs or outputs[task] is None: continue
                    gt_label = labels_dict[task][i].item()
                    task_preds = outputs[task][i]

                    if gt_label == 0: record[f'real_{task}'] = 'unlabeled'
                    else: record[f'real_{task}'] = class_names_map[task][int(gt_label) - 1] if output_type == 'classifier' else gt_label
                    
                    if output_type == 'classifier':
                        probs = torch.softmax(task_preds, dim=0)
                        pred_idx = torch.argmax(probs).item()
                        record[f'predicted_{task}'] = class_names_map[task][pred_idx]
                        for k, prob in enumerate(probs): record[f'prob_{task}_{class_names_map[task][k]}'] = prob.item()
                        if gt_label != 0:
                            all_metrics_data[task]['labels'].append(int(gt_label) - 1)
                            all_metrics_data[task]['preds'].append(pred_idx)
                            all_metrics_data[task]['filenames'].append(filenames[i])
                    else:
                        pred_value = task_preds.squeeze().item()
                        record[f'predicted_{task}'] = pred_value
                        if gt_label != 0:
                            all_metrics_data[task]['labels'].append(gt_label)
                            all_metrics_data[task]['preds'].append(pred_value)
                            all_metrics_data[task]['filenames'].append(filenames[i])
                results_list.append(record)

    print("\nInference complete. Saving results...")
    results_df = pd.DataFrame(results_list)
    output_csv_path = args.output_csv or f"{config_name}_results.csv"
    results_df.to_csv(output_csv_path, index=False)
    print(f"Results saved to {output_csv_path}")

    # --- NEW: Segregate metrics based on corner data ---
    if 'corners' in inference_df.columns:
        df_with_corners = inference_df[inference_df['corners'].notna() & (inference_df['corners'] != '')]
        df_without_corners = inference_df[~inference_df.index.isin(df_with_corners.index)]

        metrics_with_corners = filter_metrics_by_filenames(all_metrics_data, df_with_corners['filename'])
        metrics_without_corners = filter_metrics_by_filenames(all_metrics_data, df_without_corners['filename'])
        
        print_summary(metrics_with_corners, class_names_map, output_type, title="METRICS FOR IMAGES WITH CORNER DATA")
        print_summary(metrics_without_corners, class_names_map, output_type, title="METRICS FOR IMAGES WITHOUT CORNER DATA")

    print_summary(all_metrics_data, class_names_map, output_type, title="COMBINED METRICS (ALL IMAGES)")
    
    plot_context_name = os.path.splitext(os.path.basename(output_csv_path))[0]
    generate_and_save_plots(all_metrics_data, image_folder, output_type, plot_context_name, output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run inference using a trained model and its config.")
    parser.add_argument('--model-path', type=str, required=True, help='Path to the trained model .pth file.')
    parser.add_argument('--config', type=str, required=True, help='Path to the YAML config file used for training the model.')
    parser.add_argument('--csv-path', type=str, default=None, help='(Optional) Path to the CSV file with image info. Overrides the path in the config file.')
    parser.add_argument('--image-folder', type=str, default=None, help='(Optional) Path to the root folder of images. Overrides the path in the config file.')
    parser.add_argument('--output-csv', type=str, default=None, help="Path to save the output CSV with predictions. Defaults to '<config_name>_results.csv'.")
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for inference.')
    parser.add_argument('--use-train-val-split', action='store_true', help="If set, recreates the training/validation split and runs inference on the validation set.")
    parser.add_argument('--private', action='store_true', help="If set, run inference on the 'private' dataset. This overrides other data selection flags.")
    parser.add_argument('--use-full-csv', action='store_true', help="If set, runs inference on the entire provided CSV file without any 'dataset' column filtering. Used internally by train.py.")
    
    args = parser.parse_args()
    run_inference(args)