import os
import yaml
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import lr_scheduler
from torchvision import transforms, models
import pandas as pd
import numpy as np
from tqdm import tqdm
import wandb
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import datetime
import sys
from sklearn.model_selection import KFold

from models import MultiTaskMobileNetV3, MultiTaskMobileNetV2, MultiTaskMobileNetV3Large
from datasets import MultiTaskCSVDataset
from losses import MultiTaskLoss, MultiTaskRegressionLoss
from utils import plot_confusion_matrix, plot_regression_results, CenterCropHalf
from inference import run_inference
import torch, random, numpy as np

seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# --- SETUP AND UTILITY FUNCTIONS ---

def setup(config_path):
    """Load config, set up device, wandb, and generate a run name."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    mode = config['training']['mode']
    model_name = config['model']['name']
    output_type = config['model']['output_type']
    
    # --- NUEVO: Añadir la interpolación al nombre del run para identificarlo fácilmente ---
    interpolation_mode = config['training'].get('transforms', {}).get('interpolation', 'bilinear')
    interp_name = f"_{interpolation_mode}"
    
    crop_name = "_crop" if config['training'].get('use_corners_crop', False) else ""
    split_name = "_customsplit" if config['training'].get('custom_split', False) else ""
    task_name_part = ""
    if mode == 'single_task':
        task_name_part = f"_{config['training']['task_name']}"
    elif mode == 'multi_task':
        tasks_to_train = config['training'].get('tasks_to_train', ['blur', 'noise', 'exposure'])
        task_name_part = f"_{'-'.join(tasks_to_train)}"

    run_name = f"{config['run_name_base']}_{model_name}_{config['model']['input_size']}_{output_type}{task_name_part}{interp_name}{crop_name}{split_name}"
    print(f"Run Name: {run_name}")

    return config, DEVICE, run_name

def get_model(config, device):
    """Instantiate the model, optimizer, scheduler, and criterion based on config."""
    model_name = config['model']['name']
    mode = config['training']['mode']
    output_type = config['model']['output_type']
    num_classes_map = config['model']['num_classes']

    if mode == 'multi_task':
        # --- START OF FIX ---
        # Determine the tasks to train from the config, making it the single source of truth.
        tasks_to_train = config['training'].get('tasks_to_train', list(num_classes_map.keys()))

        # Dynamically build the keyword arguments for the model.
        # This will only include tasks specified in tasks_to_train.
        model_kwargs = {
            f'num_classes_{task}': num_classes_map[task] for task in tasks_to_train
        }
        model_kwargs['output_type'] = output_type
        
        # Pass the list of tasks to the model constructor if the model supports it.
        if model_name in ['MultiTaskMobileNetV3', 'MultiTaskMobileNetV2', 'MultiTaskMobileNetV3Large']:
            model_kwargs['tasks_to_train'] = tasks_to_train

        # Instantiate the model with the dynamically generated arguments
        if model_name == 'MultiTaskMobileNetV3':
            model = MultiTaskMobileNetV3(**model_kwargs)
        elif model_name == 'MultiTaskMobileNetV2':
            model = MultiTaskMobileNetV2(**model_kwargs)
        elif model_name == 'MultiTaskMobileNetV3Large':
            model = MultiTaskMobileNetV3Large(**model_kwargs)
        else:
            raise ValueError(f"Unsupported multi-task model: {model_name}")
        # --- END OF FIX ---
    else: # single_task
        task = config['training']['task_name']
        output_features = 1 if output_type == 'regressor' else num_classes_map[task]
        weights = 'IMAGENET1K_V1' if config['model']['pretrained'] else None
        
        if model_name == 'mobilenet_v3_small':
            model = models.mobilenet_v3_small(weights=weights)
            model.classifier[3] = nn.Linear(model.classifier[3].in_features, output_features)
        elif model_name == 'mobilenet_v3_large':
            model = models.mobilenet_v3_large(weights=weights)
            model.classifier[3] = nn.Linear(model.classifier[3].in_features, output_features)
        elif model_name == 'mobilenet_v2':
            model = models.mobilenet_v2(weights=weights)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, output_features)
        else:
            raise ValueError(f"Unsupported single-task model: {model_name}")

    model = model.to(device)
    
    params_to_update = model.parameters()
    if config['training']['progressive_freeze']['enabled'] and config['model']['pretrained']:
        if hasattr(model, 'features'):
            for param in model.features.parameters():
                param.requires_grad = False
            
            if mode == 'multi_task':
                params_to_update = []
                # This part will need to be made dynamic if you use it, but for now it's ok
                if 'blur' in tasks_to_train and hasattr(model, 'blur_head'): params_to_update.extend(list(model.blur_head.parameters()))
                if 'noise' in tasks_to_train and hasattr(model, 'noise_head'): params_to_update.extend(list(model.noise_head.parameters()))
                if 'exposure' in tasks_to_train and hasattr(model, 'exposure_head'): params_to_update.extend(list(model.exposure_head.parameters()))
            else: # single_task
                params_to_update = model.classifier.parameters()
        else:
            print("Warning: Progressive freeze enabled but model has no 'features' attribute. Training all parameters.")

    optimizer = torch.optim.Adam(params_to_update, lr=config['training']['lr'])
    scheduler = lr_scheduler.StepLR(optimizer, step_size=config['training']['scheduler']['step_size'], gamma=config['training']['scheduler']['gamma'])

    if output_type == 'regressor':
        if mode == 'multi_task':
            criterion = MultiTaskRegressionLoss(task_weights=config['training']['loss_weights'])
        else:
            criterion = nn.MSELoss()
    else:
        if mode == 'multi_task':
            criterion = MultiTaskLoss(task_weights=config['training']['loss_weights'])
        else:
            criterion = nn.CrossEntropyLoss(ignore_index=-1)

    return model, optimizer, scheduler, criterion

# --- DATA LOADING FUNCTIONS ---

def get_dataloaders_single_run(config, df):
    """Create dataloaders for a single train/validation run (not k-fold)."""
    mode = config['training']['mode']
    
    if mode == 'single_task':
        task = config['training']['task_name']
        print(f"Single-task mode detected for task: '{task}'. Filtering dataset to only include labeled samples.")
        label_map = config['dataset']['label_maps'].get(task, {})
        task_label_columns = list(label_map.keys())
        missing_cols = [col for col in task_label_columns if col not in df.columns]
        if missing_cols: raise ValueError(f"Label columns missing from CSV for task '{task}': {missing_cols}")
        
        original_count = len(df)
        df = df[df[task_label_columns].any(axis=1)].reset_index(drop=True)
        print(f"Filtered data for '{task}': {original_count} -> {len(df)} samples.")

    if config['training'].get('custom_split', False):
        print("Using custom train/validation split based on 'test_split' column.")
        if 'test_split' not in df.columns: raise ValueError("Custom split enabled, but 'test_split' column not in CSV.")
        df['test_split'] = df['test_split'].astype(bool)
        train_df = df[df['test_split'] == False].reset_index(drop=True)
        val_df = df[df['test_split'] == True].reset_index(drop=True)
    else:
        print("Using random train/validation split.")
        train_df = df.sample(frac=config['training']['train_split_ratio'], random_state=42)
        val_df = df.drop(train_df.index).reset_index(drop=True)

    print(f"Created split: {len(train_df)} training samples, {len(val_df)} validation samples.")
    
    return _create_dataloaders_from_dfs(config, train_df, val_df)


def get_dataloaders_for_fold(config, df, train_indices, val_indices):
    """Create dataloaders for a specific k-fold split."""
    train_df = df.loc[train_indices].reset_index(drop=True)
    val_df = df.loc[val_indices].reset_index(drop=True)
    mode = config['training']['mode']

    if mode == 'single_task':
        task = config['training']['task_name']
        print(f"Single-task mode for task '{task}'. Filtering fold data.")
        label_map = config['dataset']['label_maps'].get(task, {})
        task_label_columns = list(label_map.keys())
        
        original_train_count, original_val_count = len(train_df), len(val_df)
        train_df = train_df[train_df[task_label_columns].any(axis=1)].reset_index(drop=True)
        val_df = val_df[val_df[task_label_columns].any(axis=1)].reset_index(drop=True)
        print(f"Filtered training data for '{task}': {original_train_count} -> {len(train_df)}.")
        print(f"Filtered validation data for '{task}': {original_val_count} -> {len(val_df)}.")

    print(f"Created split: {len(train_df)} training samples, {len(val_df)} validation samples.")
    
    return _create_dataloaders_from_dfs(config, train_df, val_df)

def _create_dataloaders_from_dfs(config, train_df, val_df):
    """Helper function to create datasets and dataloaders from train/val DataFrames."""
    output_type = config['model']['output_type']
    input_size = config['model']['input_size']
    
    # --- INICIO DE LAS MODIFICACIONES ---
    
    # 1. Leer la configuración de la interpolación desde el config.
    # Usamos .get() para dar un valor por defecto ('bilinear') si no se especifica.
    transforms_config = config['training'].get('transforms', {})
    interpolation_str = transforms_config.get('interpolation', 'bilinear').upper()
    
    # 2. Mapear el string del config al objeto de PyTorch correspondiente.
    interpolation_map = {
        'BILINEAR': transforms.InterpolationMode.BILINEAR,
        'BICUBIC': transforms.InterpolationMode.BICUBIC,
        'NEAREST': transforms.InterpolationMode.NEAREST,
    }
    
    if interpolation_str not in interpolation_map:
        raise ValueError(f"Interpolation mode '{interpolation_str}' not supported. Use one of {list(interpolation_map.keys())}")
        
    interpolation_mode = interpolation_map[interpolation_str]
    print(f"Using {interpolation_str} interpolation for resizing.")

    # 3. Aplicar la interpolación seleccionada en transforms.Resize
    train_transforms_list = [
        transforms.Resize((input_size, input_size), interpolation=interpolation_mode),
        transforms.RandomHorizontalFlip(),
        # TODO vertical flip y rotacion
        
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]
    val_transforms_list = [
        transforms.Resize((input_size, input_size), interpolation=interpolation_mode),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]
    # --- FIN DE LAS MODIFICACIONES ---

    if transforms_config.get('center_crop', False):
        train_transforms_list.insert(0, CenterCropHalf())
        val_transforms_list.insert(0, CenterCropHalf())
        
    data_transforms = {
        'train': transforms.Compose(train_transforms_list),
        'val': transforms.Compose(val_transforms_list),
    }
    
    tasks = [config['training']['task_name']] if config['training']['mode'] == 'single_task' else config['training'].get('tasks_to_train', list(config['model']['num_classes'].keys()))
    config['training']['batch_size'] = 16
    config['training']['num_workers'] = 2
    train_dataset = MultiTaskCSVDataset(df=train_df, image_folder=config['data_dir'], label_maps=config['dataset']['label_maps'], tasks=tasks, transform=data_transforms['train'], output_type=output_type, use_corners_crop=config['training'].get('use_corners_crop', False))
    val_dataset = MultiTaskCSVDataset(df=val_df, image_folder=config['data_dir'], label_maps=config['dataset']['label_maps'], tasks=tasks, transform=data_transforms['val'], output_type=output_type, use_corners_crop=config['training'].get('use_corners_crop', False))
    
    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True, num_workers=config.get('num_workers', 2), pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False, num_workers=config.get('num_workers', 2), pin_memory=True)
    
    return train_loader, val_loader, train_dataset.class_names

# --- CORE TRAINING LOOP ---
def train_model(model, train_loader, val_loader, optimizer, scheduler, criterion, config, device, class_names, output_dir, fold_num=None):
    """The main training and validation loop. Works for both single run and k-fold."""
    num_epochs = config['training']['epochs']
    mode = config['training']['mode']
    output_type = config['model']['output_type']
    best_model_wts = None
    best_loss = float('inf')
    log_prefix = f"fold_{fold_num}/" if fold_num is not None else ""

    for epoch in range(num_epochs):
        epoch_str = f"Fold {fold_num} - " if fold_num is not None else ""
        print(f"\n{epoch_str}Epoch {epoch+1}/{num_epochs}")
        print('-' * 10)

        if config['training']['progressive_freeze']['enabled'] and epoch == config['training']['progressive_freeze']['unfreeze_epoch']:
            print("-" * 20, "\nUNFREEZING backbone for fine-tuning.\n", "-" * 20)
            if hasattr(model, 'features'):
                for param in model.features.parameters(): param.requires_grad = True
            optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['progressive_freeze']['lr_finetune'])
            scheduler = lr_scheduler.StepLR(optimizer, step_size=config['training']['scheduler']['step_size'], gamma=config['training']['scheduler']['gamma'])

        for phase in ['train', 'val']:
            model.train() if phase == 'train' else model.eval()
            dataloader = train_loader if phase == 'train' else val_loader
            running_loss, all_preds, all_labels = 0.0, {t: [] for t in class_names}, {t: [] for t in class_names}
            task_corrects, task_samples, task_abs_errors = {t: 0 for t in class_names}, {t: 0 for t in class_names}, {t: 0.0 for t in class_names}

            for inputs, labels_dict in tqdm(dataloader, desc=f"{phase.capitalize()} Epoch {epoch+1}"):
                inputs, labels = inputs.to(device), {t: l.to(device) for t, l in labels_dict.items()}
                single_task_labels = labels[config['training']['task_name']] if mode == 'single_task' else None

                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    
                    if output_type == 'classifier':
                        loss, _ = criterion(outputs, labels) if mode == 'multi_task' else (criterion(outputs, single_task_labels - 1), {})
                    else: # regressor
                        if mode == 'multi_task':
                           loss, _ = criterion(outputs, labels)
                        else:
                           valid_mask = single_task_labels != 0
                           loss = criterion(outputs.squeeze(-1)[valid_mask], single_task_labels[valid_mask]) if valid_mask.sum() > 0 else torch.tensor(0.0, device=device)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)

                # --- START OF FIX ---
                # The original code iterated over `outputs.items()`, which was wrong
                # because the model might output keys for which we have no labels.
                # The CORRECT approach is to iterate over the tasks we KNOW we have labels for,
                # which are the keys of the `class_names` dictionary.
                tasks_to_process = class_names.keys() if mode == 'multi_task' else [config['training']['task_name']]

                for task in tasks_to_process:
                    # Now we safely get the predictions and labels for the given task.
                    # This will never fail with a KeyError on the `labels` dict.
                    task_preds_out = outputs[task]
                    task_labels = labels[task]
                # --- END OF FIX ---

                    valid_mask = task_labels != 0
                    if valid_mask.sum() == 0: continue
                    
                    task_samples[task] += valid_mask.sum().item()
                    if output_type == 'classifier':
                        _, task_preds = torch.max(task_preds_out, 1)
                        shifted_labels = task_labels - 1
                        task_corrects[task] += torch.sum(task_preds[valid_mask] == shifted_labels[valid_mask])
                        if phase == 'val':
                            all_preds[task].extend(task_preds[valid_mask].cpu().numpy())
                            all_labels[task].extend(shifted_labels[valid_mask].cpu().numpy())
                    else:
                        task_preds = task_preds_out.squeeze(-1)
                        task_abs_errors[task] += torch.sum(torch.abs(task_preds[valid_mask] - task_labels[valid_mask]))
                        if phase == 'val':
                            all_preds[task].extend(task_preds[valid_mask].cpu().detach().numpy())
                            all_labels[task].extend(task_labels[valid_mask].cpu().numpy())
            
            if phase == 'train': scheduler.step()

            epoch_loss = running_loss / len(dataloader.dataset)
            log_dict = {f"{log_prefix}{phase}_total_loss": epoch_loss}
            print(f"\n{phase.capitalize()} Total Loss: {epoch_loss:.4f}")
            
            if output_type == 'classifier':
                task_accs = {task: float(task_corrects[task]) / task_samples[task] if task_samples[task] > 0 else 0.0 for task in class_names}
                avg_acc = np.mean(list(task_accs.values()))
                log_dict[f"{log_prefix}{phase}_avg_acc"] = avg_acc
                for task, acc in task_accs.items(): log_dict[f"{log_prefix}{phase}_{task}_acc"] = acc
            else: # regressor
                task_maes = {task: float(task_abs_errors[task]) / task_samples[task] if task_samples[task] > 0 else 0.0 for task in class_names}
                avg_mae = np.mean(list(task_maes.values()))
                log_dict[f"{log_prefix}{phase}_avg_mae"] = avg_mae
                for task, mae in task_maes.items(): log_dict[f"{log_prefix}{phase}_{task}_mae"] = mae
            
            if config['wandb']['enabled']: wandb.log(log_dict, commit=(phase == 'val'))

            if phase == 'val':
                if epoch_loss < best_loss:
                    best_loss, best_model_wts = epoch_loss, model.state_dict()
                    print(f"New best model found with val loss: {best_loss:.4f}")
    
    print(f"\nTraining finished. Best val Loss: {best_loss:.4f}")
    if config['wandb']['enabled'] and fold_num is not None:
        wandb.summary[f"fold_{fold_num}_best_val_loss"] = best_loss
    
    if best_model_wts: model.load_state_dict(best_model_wts)
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Unified Model Training Script")
    parser.add_argument('--config', type=str, default='configs/train_config.yaml', help='Path to YAML config file')
    parser.add_argument('--kfold', type=int, default=None, help='Number of folds for k-fold cross-validation. Overrides config.')
    args = parser.parse_args()

    config, device, run_name = setup(args.config)
    df = pd.read_csv(config['csv_file'])
    df = df[~df["dataset"].isin(["private", ])].copy()

    # Determine k-folds value from command line or config
    k_folds = args.kfold if args.kfold is not None else config['training'].get('k_folds', 1)

    # =================================================================================
    # --- K-FOLD CROSS-VALIDATION PATH ---
    # =================================================================================
    if k_folds > 1:
        print(f"\n--- Starting {k_folds}-Fold Cross-Validation ---")
        
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        output_dir = f"outputs/{run_name}_{timestamp}"
        os.makedirs(output_dir, exist_ok=True)
        print(f"All outputs will be saved to: {output_dir}")

        if config['wandb']['enabled']:
            wandb.init(project=config['project_name'], name=run_name, config=config, group=run_name)

        kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        fold_splits = list(kf.split(df))

        for fold, (train_indices, val_indices) in enumerate(fold_splits):
            print(f"\n{'='*20} FOLD {fold+1}/{k_folds} {'='*20}")
            train_loader, val_loader, class_names = get_dataloaders_for_fold(config, df, train_indices, val_indices)
            
            print("Initializing new model for this fold...")
            model, optimizer, scheduler, criterion = get_model(config, device)
            
            trained_model = train_model(model, train_loader, val_loader, optimizer, scheduler, criterion, config, device, class_names, output_dir, fold_num=fold+1)
            
            final_model_path = os.path.join(output_dir, f"fold_{fold+1}_best_final.pth")
            print(f"Saving final best model for fold {fold+1} to {final_model_path}")
            torch.save(trained_model.state_dict(), final_model_path)
        
        print(f"\n{'='*20} K-FOLD TRAINING COMPLETE {'='*20}")
        print("Starting inference on each fold's validation set...")
        # ... (Inference logic) ...

    # =================================================================================
    # --- SINGLE TRAIN/VALIDATION RUN PATH ---
    # =================================================================================
    else:
        print("\n--- Starting Single Train/Validation Run ---")
        output_dir = "models"
        os.makedirs(output_dir, exist_ok=True)
        output_filename = os.path.join(output_dir, f"{run_name}.pth")

        if config['wandb']['enabled']:
            wandb.init(project=config['project_name'], name=run_name, config=config)

        train_loader, val_loader, class_names = get_dataloaders_single_run(config, df)
        model, optimizer, scheduler, criterion = get_model(config, device)
        trained_model = train_model(model, train_loader, val_loader, optimizer, scheduler, criterion, config, device, class_names, output_dir)
        
        print(f"\nSaving best model to {output_filename}")
        torch.save(trained_model.state_dict(), output_filename)
        if config['wandb']['enabled']:
            wandb.save(output_filename)

    if config['wandb']['enabled']:
        wandb.finish()
    print("\nDone.")
