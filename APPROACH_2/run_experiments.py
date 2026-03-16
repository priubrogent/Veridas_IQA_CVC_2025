import pandas as pd
import numpy as np
import os
import glob
import yaml
from sklearn.model_selection import KFold
from collections import defaultdict
import traceback

# IMPORTANT: Make sure this script can import your enhanced inference function.
from inference_enhanced import run_inference

# ==============================================================================
# 1. DEFINE THE EXCEL FILE
# ==============================================================================
EXCEL_FILE = 'experiment_results_simple.xlsx'

# ==============================================================================
# 2. DEFINE THE EXPERIMENTS YOU WANT TO RUN NOW
# ==============================================================================
experiments_to_run = [
    # --- FULL IMAGE ---
    {
        "split_type": "random", "group1": "FULL IMAGE", "group2": "1,2,3",
        "kfold_dir": "reg_multi_v3small_2025-09-12_14-36-57",
        "config": "configs/reg_multi_v3small.yaml",
    },
    {
        "split_type": "random", "group1": "FULL IMAGE", "group2": "1,2",
        "kfold_dir": "reg_12_v3small_2025-09-12_14-36-53",
        "config": "configs/reg_12_v3small.yaml",
    },
    {
        "split_type": "random", "group1": "FULL IMAGE", "group2": "1,3",
        "kfold_dir": "reg_13_v3small_2025-09-12_14-36-57",
        "config": "configs/reg_13_v3small.yaml",
    },
    {
        "split_type": "random", "group1": "FULL IMAGE", "group2": "2,3",
        "kfold_dir": "reg_23_v3small_2025-09-12_14-36-53",
        "config": "configs/reg_23_v3small.yaml",
    },
    {
        "split_type": "random", "group1": "FULL IMAGE", "group2": "SINGLE_MODELS",
        "kfold_dir": "reg_single_blur_v3small_2025-09-12_14-36-53",
        "config": "configs/reg_single_blur_v3small.yaml",
    },
    {
        "split_type": "random", "group1": "FULL IMAGE", "group2": "SINGLE_MODELS",
        "kfold_dir": "reg_single_noise_v3small_2025-09-12_14-36-53",
        "config": "configs/reg_single_noise_v3small.yaml",
    },
    {
        "split_type": "random", "group1": "FULL IMAGE", "group2": "SINGLE_MODELS",
        "kfold_dir": "reg_single_exposure_v3small_2025-09-12_14-36-57",
        "config": "configs/reg_single_exposure_v3small.yaml",
    },

    # --- CROP ---
    {
        "split_type": "random", "group1": "CROP", "group2": "1,2,3",
        "kfold_dir": "reg_multi_v3small_crop_2025-09-12_14-36-55",
        "config": "configs/reg_multi_v3small_crop.yaml",
    },
    {
        "split_type": "random", "group1": "CROP", "group2": "1,2",
        "kfold_dir": "reg_12_v3small_crop_2025-09-12_14-36-51",
        "config": "configs/reg_12_v3small_crop.yaml",
    },
    {
        "split_type": "random", "group1": "CROP", "group2": "1,3",
        "kfold_dir": "reg_13_v3small_crop_2025-09-12_14-36-55",
        "config": "configs/reg_13_v3small_crop.yaml",
    },
    {
        "split_type": "random", "group1": "CROP", "group2": "2,3",
        "kfold_dir": "reg_23_v3small_crop_2025-09-12_14-36-51",
        "config": "configs/reg_23_v3small_crop.yaml",
    },
    {
        "split_type": "random", "group1": "CROP", "group2": "SINGLE_MODELS",
        "kfold_dir": "reg_single_blur_v3small_crop_2025-09-12_14-36-51",
        "config": "configs/reg_single_blur_v3small_crop.yaml",
    },
    {
        "split_type": "random", "group1": "CROP", "group2": "SINGLE_MODELS",
        "kfold_dir": "reg_single_noise_v3small_crop_2025-09-12_14-36-51",
        "config": "configs/reg_single_noise_v3small_crop.yaml",
    },
    {
        "split_type": "random", "group1": "CROP", "group2": "SINGLE_MODELS",
        "kfold_dir": "reg_single_exposure_v3small_crop_2025-09-12_14-36-55",
        "config": "configs/reg_single_exposure_v3small_crop.yaml",
    },

    # --- FULL TRAIN CROP INF ---
    {
        "split_type": "random", "group1": "FULL TRAIN CROP INF", "group2": "1,2,3",
        "kfold_dir": "reg_multi_v3small_2025-09-12_14-36-57",
        "config": "configs/reg_multi_v3small_crop_inf.yaml",
    },
    {
        "split_type": "random", "group1": "FULL TRAIN CROP INF", "group2": "1,2",
        "kfold_dir": "reg_12_v3small_2025-09-12_14-36-53",
        "config": "configs/reg_12_v3small_crop_inf.yaml",
    },
    {
        "split_type": "random", "group1": "FULL TRAIN CROP INF", "group2": "1,3",
        "kfold_dir": "reg_13_v3small_2025-09-12_14-36-57",
        "config": "configs/reg_13_v3small_crop_inf.yaml",
    },
    {
        "split_type": "random", "group1": "FULL TRAIN CROP INF", "group2": "2,3",
        "kfold_dir": "reg_23_v3small_2025-09-12_14-36-53",
        "config": "configs/reg_23_v3small_crop_inf.yaml",
    },
    {
        "split_type": "random", "group1": "FULL TRAIN CROP INF", "group2": "SINGLE_MODELS",
        "kfold_dir": "reg_single_blur_v3small_2025-09-12_14-36-53",
        "config": "configs/reg_single_blur_v3small_crop_inf.yaml",
    },
    {
        "split_type": "random", "group1": "FULL TRAIN CROP INF", "group2": "SINGLE_MODELS",
        "kfold_dir": "reg_single_noise_v3small_2025-09-12_14-36-53",
        "config": "configs/reg_single_noise_v3small_crop_inf.yaml",
    },
    {
        "split_type": "random", "group1": "FULL TRAIN CROP INF", "group2": "SINGLE_MODELS",
        "kfold_dir": "reg_single_exposure_v3small_2025-09-12_14-36-57",
        "config": "configs/reg_single_exposure_v3small_crop_inf.yaml",
    },

]

# ==============================================================================
# SCRIPT LOGIC (No need to edit below this line)
# ==============================================================================

def get_sheet_name(split_type):
    """Maps split_type to the Excel sheet name."""
    if split_type == 'random': return 'Random Split'
    if split_type == 'custom': return 'Custom Split'
    if split_type == 'private': return 'Private Dataset'
    raise ValueError(f"Unknown split_type: {split_type}")

def process_metrics(metrics, is_kfold=False):
    """Processes raw metrics into a flat dictionary with simple column names."""
    flat_results = {}
    task_map = {1: 'Blur', 2: 'Noise', 3: 'Exposure'}
    metric_order = ['mae', 'mse', 'sd', 'acc']

    for task_num, task_name in task_map.items():
        if task_name.lower() in metrics:
            task_metrics = metrics[task_name.lower()]
            for metric in metric_order:
                # Create simple, flat column name like "Blur_MAE"
                col_name = f"{task_name}_{metric.upper()}"
                value = task_metrics.get(metric)
                
                if is_kfold and value is not None and len(value) > 0:
                    mean, std = np.mean(value), np.std(value)
                    if metric == 'acc': flat_results[col_name] = f"{mean:.2%} ± {std:.2%}"
                    else: flat_results[col_name] = f"{mean:.4f} ± {std:.4f}"
                elif not is_kfold:
                    flat_results[col_name] = value
    return flat_results

def run_single_inference(exp_config):
    # This function is correct and does not need changes
    print(f"Running single model inference for: {exp_config['group1']} / {exp_config['group2']}")
    args = { "model_path": exp_config['model_path'], "config": exp_config['config'], "batch_size": 64, "output_csv": None, "csv_path": None, "image_folder": None, "use_train_val_split": exp_config['split_type'] in ['random', 'custom'], "private": exp_config['split_type'] == 'private', "use_full_csv": False, }
    raw_metrics = run_inference(args)
    return process_metrics(raw_metrics, is_kfold=False)

def run_kfold_inference(exp_config):
    # This function is correct and does not need changes
    kfold_dir, config_path = exp_config['kfold_dir'], exp_config['config']
    print(f"Running k-fold inference for: {exp_config['group1']} / {exp_config['group2']}")
    model_paths = sorted(glob.glob(os.path.join(kfold_dir, "fold_*_best_final.pth")))
    k_folds = len(model_paths)
    if k_folds == 0: raise FileNotFoundError(f"No model files ('fold_*_best_final.pth') found in {kfold_dir}")
    print(f"Inferred {k_folds} folds.")
    with open(config_path, 'r') as file: config = yaml.safe_load(file)
    df = pd.read_csv(config['csv_file']); df = df[~df["dataset"].isin(["private", ])].copy()
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    aggregated_metrics = defaultdict(lambda: defaultdict(list))
    for fold_num, (model_path, (_, val_indices)) in enumerate(zip(model_paths, kf.split(df))):
        print(f"--- Processing Fold {fold_num + 1}/{k_folds} ---")
        val_df_fold = df.iloc[val_indices]
        temp_csv_path = os.path.join(kfold_dir, f"temp_val_data_fold_{fold_num + 1}.csv")
        val_df_fold.to_csv(temp_csv_path, index=False)
        args = { "model_path": model_path, "config": config_path, "csv_path": temp_csv_path, "use_full_csv": True, "batch_size": 64, "output_csv": None, "image_folder": None, "private": False, "use_train_val_split": False, }
        metrics = run_inference(args)
        for task, task_metrics in metrics.items():
            for key, value in task_metrics.items():
                if value is not None: aggregated_metrics[task][key].append(value)
        os.remove(temp_csv_path)
    return process_metrics(aggregated_metrics, is_kfold=True)

def main():
    all_sheets = {}
    try:
        # Reading is now much simpler
        all_sheets = pd.read_excel(EXCEL_FILE, sheet_name=None)
        print(f"Loaded existing results from '{EXCEL_FILE}'.")
    except FileNotFoundError:
        print(f"'{EXCEL_FILE}' not found. A new file will be created.")
    except Exception as e:
        print(f"Could not load '{EXCEL_FILE}'. A new file will be created. Error: {e}")
        all_sheets = {}

    for i, exp in enumerate(experiments_to_run):
        print(f"\n\n{'='*30} RUNNING EXPERIMENT {i+1}/{len(experiments_to_run)} {'='*30}")
        try:
            if "kfold_dir" in exp: results = run_kfold_inference(exp)
            elif "model_path" in exp: results = run_single_inference(exp)
            else: print("Skipping invalid config."); continue

            sheet_name = get_sheet_name(exp['split_type'])
            
            if sheet_name not in all_sheets:
                all_sheets[sheet_name] = pd.DataFrame()
            
            df = all_sheets[sheet_name]

            # --- START OF FIX: ROBUST ROW UPDATE LOGIC ---
            # Add identifying info to the results dictionary
            results['Type'] = exp['group1']
            results['Tasks'] = str(exp['group2'])

            # Check if an existing row needs to be removed.
            # This check is now safe and handles empty/new DataFrames.
            if 'Type' in df.columns and 'Tasks' in df.columns:
                existing_row_mask = (df['Type'] == exp['group1']) & (df['Tasks'] == str(exp['group2']))
                # If a matching row exists, drop it
                if existing_row_mask.any():
                    df = df[~existing_row_mask]

            # Append the new/updated results as a new row
            new_row_df = pd.DataFrame([results])
            df = pd.concat([df, new_row_df], ignore_index=True)
            # --- END OF FIX ---
            
            all_sheets[sheet_name] = df
            print(f"Successfully processed and queued results for sheet '{sheet_name}'.")

        except Exception as e:
            print(f"\n!!!!!! ERROR processing experiment '{exp.get('group1', 'N/A')}/{exp.get('group2', 'N/A')}' !!!!!!")
            print(f"Error: {e}"); traceback.print_exc()

    print(f"\nSaving all results to '{EXCEL_FILE}'...")
    with pd.ExcelWriter(EXCEL_FILE, engine='xlsxwriter') as writer:
        for sheet_name, df in all_sheets.items():
            if df.empty: continue
            
            # Reorder columns for consistency: Type, Tasks, then all metrics
            id_cols = ['Type', 'Tasks']
            metric_cols = [col for col in df.columns if col not in id_cols]
            # Sort metric columns alphabetically for a consistent order
            df_sorted = df[id_cols + sorted(metric_cols)]

            # Writing is now simple and robust
            df_sorted.to_excel(writer, sheet_name=sheet_name, index=False)

            # Optional: Add some auto-formatting for readability
            worksheet = writer.sheets[sheet_name]
            # Autofit all columns for better readability
            for i, col in enumerate(df_sorted.columns):
                # find length of column i
                column_len = df_sorted[col].astype(str).str.len().max()
                # Setting the length of the column i
                column_len = max(column_len, len(col)) + 2
                worksheet.set_column(i, i, column_len)


    print("Save complete.")

if __name__ == "__main__":
    # Ensure dummy functions are defined if the full code is not pasted
    if 'run_single_inference' not in globals():
        def run_single_inference(exp_config): pass
    if 'run_kfold_inference' not in globals():
        def run_kfold_inference(exp_config): pass
    main()