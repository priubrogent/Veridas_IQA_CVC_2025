# inference_enhanced.py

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
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error
import time

# Assume these imports work from your project structure
from models import MultiTaskMobileNetV3, MultiTaskMobileNetV2, MultiTaskMobileNetV3Large
from datasets import MultiTaskCSVDatasetInference as MultiTaskCSVDataset
from utils import CenterCropHalf, plot_prediction_distribution

# ==============================================================================
# FUNCTION TO SAVE RAW RESULTS TO CSV
# ==============================================================================
def save_raw_results_to_csv(raw_results, output_type, model_path):
    """
    Saves the raw prediction results for each regression task to a separate CSV file.

    Each CSV file includes the filename, label, prediction, absolute error, and a
    boolean indicating if the prediction was within the correct range (+/- 0.5).
    The naming convention is identical to the corresponding HTML plot.
    """
    if output_type != 'regressor':
        print("\nSkipping CSV generation: not a regression task.")
        return

    print("\nSaving raw inference results to CSV files...")
    CORRECT_RANGE_THRESHOLD = 0.5
    model_name_base = os.path.splitext(os.path.basename(model_path))[0]

    for task, data in raw_results.items():
        if not data or not data.get('labels'):
            continue

        print(f"  - Generating CSV for '{task}' task...")
        
        df = pd.DataFrame({
            'filename': data['filenames'],
            'label': data['labels'],
            'prediction': data['preds']
        })

        df['absolute_error'] = (df['prediction'] - df['label']).abs()
        df['is_correct'] = df['absolute_error'] <= CORRECT_RANGE_THRESHOLD

        ### --- MODIFIED LINE: Changed prefix to match the plot naming --- ###
        output_filename = f'distribution_plot_{model_name_base}_{task}.csv'
        
        df.to_csv(output_filename, index=False, float_format='%.4f')
        
        print(f"    -> Raw results saved to {output_filename}")


# ==============================================================================
# PLOTTING FUNCTION
# ==============================================================================
def generate_interactive_regression_plots(raw_results, image_folder, output_type, model_path):
    """Generates and saves interactive distribution plots for regression tasks."""
    if output_type != 'regressor':
        print("Skipping plot generation: not a regression task.")
        return

    print("\nGenerating interactive regression plots...")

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

    model_name_base = os.path.splitext(os.path.basename(model_path))[0]

    for task, data in raw_results.items():
        if not data or not data.get('labels'):
            continue

        print(f"  - Generating plot for '{task}' task...")
        
        image_paths = [os.path.join(image_folder, fname).replace(os.sep, '/') for fname in data['filenames']]
        
        fig = plot_prediction_distribution(
            y_true=data['labels'],
            y_pred=data['preds'],
            filenames=data['filenames'],
            image_paths=image_paths,
            title=f'Prediction Distribution for {task.capitalize()} ({model_name_base})'
        )

        output_filename = f'distribution_plot_{model_name_base}_{task}.html'
        
        html_content = fig.to_html(full_html=False, include_plotlyjs='cdn')
        full_html = f"""
        <html>
        <head><title>Distribution Plot: {task.capitalize()}</title></head>
        <body>
        {html_content}
        {click_js_script}
        </body>
        </html>
        """

        with open(output_filename, 'w', encoding='utf-8') as f:
            f.write(full_html)
        
        print(f"    -> Interactive plot saved to {output_filename}")


# ==============================================================================
# EXISTING FUNCTIONS (with modifications in run_inference)
# ==============================================================================

def calculate_and_print_summary(metrics_data, output_type):
    """Calculates all metrics, including the new Out-of-Range distance."""
    returned_metrics = {}
    CORRECT_RANGE_THRESHOLD = 0.5

    for task, data in metrics_data.items():
        if not data or not data.get('labels'): continue
        labels, preds = np.array(data['labels']), np.array(data['preds'])
        if len(labels) == 0: continue
        
        task_metrics = {}
        if output_type == 'regressor':
            abs_errors = np.abs(preds - labels)
            task_metrics['mae'] = np.mean(abs_errors)
            task_metrics['mse'] = np.mean(abs_errors**2)
            task_metrics['sd'] = np.std(abs_errors)
            task_metrics['acc'] = np.mean(abs_errors <= CORRECT_RANGE_THRESHOLD)
            
            wrong_indices = np.where(abs_errors > CORRECT_RANGE_THRESHOLD)[0]
            if len(wrong_indices) > 0:
                out_of_range_distances = abs_errors[wrong_indices] - CORRECT_RANGE_THRESHOLD
                task_metrics['out_of_range_mean_dist'] = np.mean(out_of_range_distances)
            else:
                task_metrics['out_of_range_mean_dist'] = 0.0
        else: # Classifier
             task_metrics['acc'] = accuracy_score(labels, preds)
        returned_metrics[task] = task_metrics
    return returned_metrics

def get_dataloader(config, args, data_transform):
    """Loads data and applies the new corner filtering logic."""
    csv_path = args.get('csv_path') or config['csv_file']
    image_folder = args.get('image_folder') or config['data_dir']
    df = pd.read_csv(csv_path)

    if args.get('private'):
        inference_df = df[df["dataset"] == "private"].copy()
    elif args.get('use_full_csv'):
        inference_df = df.copy()
    elif args.get('use_train_val_split'):
        full_df = df[~df["dataset"].isin(["private", ])].copy()
        if config['training'].get('custom_split', False):
            val_df = full_df[full_df['test_split'] == True].reset_index(drop=True)
        else:
            train_df = full_df.sample(frac=config['training']['train_split_ratio'], random_state=42)
            val_df = full_df.drop(train_df.index).reset_index(drop=True)
        inference_df = val_df
    
    corner_filter = args.get('corner_filter')
    if corner_filter:
        print(f"Applying corner filter: {corner_filter}")
        if 'corners' not in inference_df.columns:
            print("Warning: 'corners' column not found for filtering. Returning empty dataset.")
            inference_df = inference_df.iloc[0:0] # Return empty dataframe
        else:
            has_corners = inference_df['corners'].notna() & (inference_df['corners'] != '')
            if corner_filter == 'with_corners':
                inference_df = inference_df[has_corners]
            elif corner_filter == 'without_corners':
                inference_df = inference_df[~has_corners]

    if len(inference_df) == 0:
        print("No samples found after filtering.")
        return None, None
    
    tasks = [config['training']['task_name']] if config['training']['mode'] == 'single_task' else config['training'].get('tasks_to_train', list(config['model']['num_classes'].keys()))
    dataset = MultiTaskCSVDataset(
        df=inference_df, image_folder=image_folder, label_maps=config['dataset']['label_maps'],
        tasks=tasks, transform=data_transform, output_type=config['model']['output_type'],
        use_corners_crop=config.get('training', {}).get('use_corners_crop', False)
    )
    dataloader = DataLoader(dataset, batch_size=args.get('batch_size', 32), shuffle=False, num_workers=config.get('num_workers', 4))
    return dataloader, dataset

def load_model_from_config(config, device):
    model_name, mode, output_type = config['model']['name'], config['training']['mode'], config['model']['output_type']
    num_classes_map = config['model']['num_classes']
    if mode == 'multi_task':
        model_kwargs = { 'num_classes_blur': num_classes_map['blur'], 'num_classes_noise': num_classes_map['noise'], 'num_classes_exposure': num_classes_map['exposure'], 'output_type': output_type, 'tasks_to_train': config['training'].get('tasks_to_train', ['blur', 'noise', 'exposure']) }
        if model_name == 'MultiTaskMobileNetV3': model = MultiTaskMobileNetV3(**model_kwargs)
        elif model_name == 'MultiTaskMobileNetV2': model = MultiTaskMobileNetV2(**model_kwargs)
        else: model = MultiTaskMobileNetV3Large(**model_kwargs)
    else:
        task = config['training']['task_name']
        output_features = 1 if output_type == 'regressor' else num_classes_map[task]
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, output_features)
    return model.to(device)

def run_inference(args):
    """
    Main inference function. 
    Returns metrics, raw results (with filenames), and avg inference time.
    Also saves interactive plots and raw results to CSV files for regression tasks.
    """
    with open(args['config'], 'r') as file: config = yaml.safe_load(file)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    input_size = config['model']['input_size']
    transform_list = [transforms.Resize((input_size, input_size)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    if config['training']['transforms']['center_crop']:
        transform_list.insert(0, CenterCropHalf())
    data_transform = transforms.Compose(transform_list)

    dataloader, dataset = get_dataloader(config, args, data_transform)
    if dataloader is None:
        return {}, {}, 0.0

    model = load_model_from_config(config, DEVICE)
    model.load_state_dict(torch.load(args['model_path'], map_location=DEVICE))
    model.eval()

    tasks = dataset.tasks
    output_type = config['model']['output_type']
    raw_results = {task: {'preds': [], 'labels': [], 'filenames': []} for task in tasks}
    
    total_samples = 0
    total_time = 0.0

    with torch.no_grad():
        if DEVICE.type == 'cuda': torch.cuda.synchronize()
        start_time = time.time()

        for inputs, labels_dict, filenames in tqdm(dataloader, desc="Predicting", leave=False):
            total_samples += len(filenames)
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            if config['training']['mode'] == 'single_task': outputs = {tasks[0]: outputs}

            for task in tasks:
                if task not in outputs or outputs[task] is None: continue
                gt_labels = labels_dict[task]
                valid_mask = gt_labels != 0
                if not valid_mask.any(): continue
                
                valid_filenames = np.array(filenames)[valid_mask.cpu().numpy()]
                if output_type == 'classifier':
                    _, preds = torch.max(outputs[task], 1)
                    raw_results[task]['preds'].extend(preds[valid_mask].cpu().numpy())
                    raw_results[task]['labels'].extend((gt_labels[valid_mask] - 1).cpu().numpy())
                    raw_results[task]['filenames'].extend(valid_filenames)
                else: # Regressor
                    preds = outputs[task].squeeze(-1)
                    raw_results[task]['preds'].extend(preds[valid_mask].cpu().numpy())
                    raw_results[task]['labels'].extend(gt_labels[valid_mask].cpu().numpy())
                    raw_results[task]['filenames'].extend(valid_filenames)

        if DEVICE.type == 'cuda': torch.cuda.synchronize()
        end_time = time.time()
        total_time = end_time - start_time
    
    avg_time_per_image = total_time / total_samples if total_samples > 0 else 0.0
    final_metrics = calculate_and_print_summary(raw_results, output_type)
    
    # Use a more descriptive name for output files if provided
    model_path_for_output = args.get('model_name_for_plot', args['model_path'])
    
    if args.get('generate_plots'):
        image_folder = args.get('image_folder') or config['data_dir']
        generate_interactive_regression_plots(
            raw_results, 
            image_folder, 
            output_type, 
            model_path_for_output
        )

    # Always try to save the CSVs; the function itself will check if it's a regression task.
    save_raw_results_to_csv(
        raw_results,
        output_type,
        model_path_for_output
    )
    
    return final_metrics, raw_results, avg_time_per_image