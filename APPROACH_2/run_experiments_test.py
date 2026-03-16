import pandas as pd
import numpy as np
import os
import glob
import yaml
import sys
import tempfile
import traceback
from sklearn.model_selection import KFold
from collections import defaultdict

from inference_enhanced import run_inference, calculate_and_print_summary, generate_interactive_regression_plots

# ==============================================================================
# 1. DEFINE THE EXCEL FILE
# ==============================================================================
EXCEL_FILE = 'experiments_shuffle.xlsx'

# ==============================================================================
# 2. DEFINE THE EXPERIMENTS YOU WANT TO RUN NOW
# ==============================================================================
experiments_to_run = [
    # ==========================================================================
    # 1. BILINEAR (REGULAR) INTERPOLATION MODELS - SIZE 224
    # ==========================================================================

    # --- Multi-Task: Blur, Noise, Exposure (1,2,3) - Bilinear ---
    {
        "split_type": "custom",
        "group1": "STANDARD",
        "group2": "1,2,3 (no SHUFFLE 0)",
        "model_path": "models/reg_multi_v3small_TEST0_SEED_MultiTaskMobileNetV3_224_regressor_blur-noise-exposure_bilinear_customsplit.pth",
        "config": "configs/test/reg_multi_v3small_split.yaml",
    },
    {
        "split_type": "custom",
        "group1": "STANDARD",
        "group2": "1,2,3 (no SHUFFLE 1)",
        "model_path": "models/reg_multi_v3small_TEST1_SEED_MultiTaskMobileNetV3_224_regressor_blur-noise-exposure_bilinear_customsplit.pth",
        "config": "configs/test/reg_multi_v3small_split1.yaml",
    },
        {
        "split_type": "custom",
        "group1": "STANDARD",
        "group2": "1,2,3 (no SHUFFLE 2)",
        "model_path": "models/reg_multi_v3small_TEST2_SEED_MultiTaskMobileNetV3_224_regressor_blur-noise-exposure_bilinear_customsplit.pth",
        "config": "configs/test/reg_multi_v3small_split2.yaml",
    },
    {
        "split_type": "custom",
        "group1": "STANDARD",
        "group2": "1,2,3 (SHUFFLE 0)",
        "model_path": "models/reg_multi_v3small_TEST0_NOSEED_MultiTaskMobileNetV3_224_regressor_blur-noise-exposure_bilinear_customsplit.pth",
        "config": "configs/test/reg_multi_v3small_split.yaml",
    },
        {
        "split_type": "custom",
        "group1": "STANDARD",
        "group2": "1,2,3 (SHUFFLE 1)",
        "model_path": "models/reg_multi_v3small_TEST1_NOSEED_MultiTaskMobileNetV3_224_regressor_blur-noise-exposure_bilinear_customsplit.pth",
        "config": "configs/test/reg_multi_v3small_split1.yaml",
    },
    {
        "split_type": "custom",
        "group1": "STANDARD",
        "group2": "1,2,3 (SHUFFLE 2)",
        "model_path": "models/reg_multi_v3small_TEST2_NOSEED_MultiTaskMobileNetV3_224_regressor_blur-noise-exposure_bilinear_customsplit.pth",
        "config": "configs/test/reg_multi_v3small_split2.yaml",
    },
        {
        "split_type": "custom",
        "group1": "HYBRID",
        "group2": "1,2,3 (SHUFFLE 2)",
        "model_path": "models/size224_MultiTaskMobileNetV3_224_regressor_blur-noise-exposure_bilinear_crop_customsplit.pth",
        "hybrid_base_model": "models/size224_MultiTaskMobileNetV3_224_regressor_blur-noise-exposure_bilinear_customsplit.pth",
        "config": "configs/reg_multi_v3small_crop_split.yaml",
    },

]
# ==============================================================================
# SCRIPT LOGIC (No need to edit below this line)
# ==============================================================================
def get_sheet_name(split_type, is_kfold):
    base_name = {'random': 'Random Split', 'custom': 'Custom Split', 'private': 'Private Dataset'}.get(split_type)
    if not base_name: raise ValueError(f"Unknown split_type: {split_type}")
    return f"{base_name} (K-Fold)" if is_kfold else base_name

def create_temp_config_if_needed(original_config_path, data_dir_override, csv_file_override):
    """
    Creates a temporary config file if overrides are provided.
    Returns the path to the config file to use (original or temp) and a path to clean up.
    """
    if not data_dir_override and not csv_file_override:
        return original_config_path, None  # No overrides, use original, nothing to clean up

    with open(original_config_path, 'r') as f:
        config = yaml.safe_load(f)

    if data_dir_override:
        print(f"  -> Overriding 'data_dir' with: {data_dir_override}")
        config['data_dir'] = data_dir_override

    if csv_file_override:
        print(f"  -> Overriding 'csv_file' with: {csv_file_override}")
        config['csv_file'] = csv_file_override

    # Create a temporary file to store the modified config
    temp_file = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.yaml', encoding='utf-8')
    yaml.dump(config, temp_file)
    temp_file.close() # Close it so run_inference can open it

    return temp_file.name, temp_file.name # Return path for use and path for cleanup

def process_metrics(metrics, is_kfold=False, output_type='regressor'):
    flat_results = {}
    task_map = {1: 'Blur', 2: 'Noise', 3: 'Exposure'}
    metric_order = ['mae', 'mse', 'sd', 'acc', 'out_of_range_mean_dist']
    for task_num, task_name in task_map.items():
        if task_name.lower() in metrics:
            task_metrics = metrics[task_name.lower()]
            for metric in metric_order:
                if metric not in task_metrics: continue
                value = task_metrics.get(metric)
                if is_kfold:
                    if value is not None and len(value) > 0:
                        mean, std = np.mean(value), np.std(value)
                        flat_results[f"{task_name}_{metric.upper()}_Mean"] = mean
                        flat_results[f"{task_name}_{metric.upper()}_Std"] = std
                else:
                    flat_results[f"{task_name}_{metric.upper()}"] = value
    return flat_results

def get_counts_from_raw(raw_data):
    """Helper function to get image counts per task from raw inference results."""
    return {
        'Blur_N': len(raw_data.get('blur', {}).get('labels', [])),
        'Noise_N': len(raw_data.get('noise', {}).get('labels', [])),
        'Exposure_N': len(raw_data.get('exposure', {}).get('labels', []))
    }

### --- EVALUATION FUNCTIONS FOR ALL 4 SCENARIOS --- ###

def run_standard_single(exp_config, data_dir_override=None, csv_file_override=None):
    print(f"--- Running STANDARD Single Model Evaluation for: {exp_config['group1']} / {exp_config['group2']} ---")
    temp_config_path, cleanup_path = None, None
    try:
        temp_config_path, cleanup_path = create_temp_config_if_needed(
            exp_config['config'], data_dir_override, csv_file_override
        )
        args = {
            "model_path": exp_config['model_path'], "config": temp_config_path,
            "use_train_val_split": exp_config['split_type'] in ['random', 'custom'],
            "private": exp_config['split_type'] == 'private',
            "batch_size": 64,
            "generate_plots": exp_config.get('generate_plots', True),
        }
        metrics, raw_results, _ = run_inference(args)
        with open(temp_config_path, 'r') as f: config = yaml.safe_load(f)

        counts = get_counts_from_raw(raw_results)
        processed = process_metrics(metrics, is_kfold=False, output_type=config['model']['output_type'])
        
        final_result = {**counts, **processed}
        final_result['Type'] = exp_config['group1']
        final_result['Tasks'] = str(exp_config['group2'])
        return [final_result]
    finally:
        if cleanup_path: os.remove(cleanup_path)


def run_hybrid_single(exp_config, data_dir_override=None, csv_file_override=None):
    print(f"--- Running HYBRID Single Model Evaluation for: {exp_config['group1']} / {exp_config['group2']} ---")
    temp_config_path, cleanup_path = None, None
    try:
        temp_config_path, cleanup_path = create_temp_config_if_needed(
            exp_config['config'], data_dir_override, csv_file_override
        )
        crop_model_path, base_model_path = exp_config['model_path'], exp_config['hybrid_base_model']
        with open(temp_config_path, 'r') as file: config = yaml.safe_load(file)
        output_type = config['model']['output_type']
        
        generate_plots_flag = exp_config.get('generate_plots', True)
        
        common_args = {
            "config": temp_config_path, "use_train_val_split": exp_config['split_type'] in ['random', 'custom'],
            "private": exp_config['split_type'] == 'private', "batch_size": 64,
            "generate_plots": generate_plots_flag,
        }
        
        base_name_crop = os.path.splitext(os.path.basename(crop_model_path))[0]
        base_name_base = os.path.splitext(os.path.basename(base_model_path))[0]

        # --- INFERENCE 1: Crop model on images WITH corners ---
        # `run_inference` internally filters the dataset. `raw_crop` will only contain 'with_corners' data.
        args_crop = { **common_args, "model_path": crop_model_path, "corner_filter": "with_corners", "model_name_for_plot": f"{base_name_crop}_WITH_CORNERS"}
        metrics_crop, raw_crop, _ = run_inference(args_crop)
        
        # --- INFERENCE 2: Full image model on images WITHOUT corners ---
        # `raw_base` will only contain 'without_corners' data.
        args_base = { **common_args, "model_path": base_model_path, "corner_filter": "without_corners", "model_name_for_plot": f"{base_name_base}_WITHOUT_CORNERS" }
        metrics_base, raw_base, _ = run_inference(args_base)

        # --- INFERENCE 3: Crop model on images WITHOUT corners (Diagnostic) ---
        # `raw_crop_on_no_corners` will also only contain 'without_corners' data.
        print("--- Running Diagnostic: Crop Model on images WITHOUT corners ---")
        args_crop_on_no_corners = { **common_args, "model_path": crop_model_path, "corner_filter": "without_corners", "model_name_for_plot": f"{base_name_crop}_WITHOUT_CORNERS_CROP" }
        metrics_crop_on_no_corners, raw_crop_on_no_corners, _ = run_inference(args_crop_on_no_corners)
        
        # --- COMBINE results for the final hybrid model ---
        combined_raw = {}
        all_tasks = set(raw_crop.keys()) | set(raw_base.keys())
        for task in all_tasks:
            combined_raw[task] = {
                'preds': raw_crop.get(task, {}).get('preds', []) + raw_base.get(task, {}).get('preds', []),
                'labels': raw_crop.get(task, {}).get('labels', []) + raw_base.get(task, {}).get('labels', []),
                'filenames': raw_crop.get(task, {}).get('filenames', []) + raw_base.get(task, {}).get('filenames', [])
            }
        metrics_hybrid = calculate_and_print_summary(combined_raw, output_type)
        
        if generate_plots_flag:
            print("\n--- Generating plot for HYBRID COMBINED result ---")
            image_folder = config['data_dir']
            combined_model_path_for_plot = f"{base_name_crop}_HYBRID_COMBINED.pth"
            generate_interactive_regression_plots(raw_results=combined_raw, image_folder=image_folder, output_type=output_type, model_path=combined_model_path_for_plot)

        # --- Process all metrics and counts for Excel output ---
        # `get_counts_from_raw` is called on the filtered raw data, ensuring correct counts for each subset.
        def create_result_row(counts, metrics, model_type_suffix):
            processed = {**counts, **process_metrics(metrics, False, output_type)}
            processed['Type'] = f"{exp_config['group1']} {model_type_suffix}"
            processed['Tasks'] = str(exp_config['group2'])
            return processed

        results = [
            create_result_row(get_counts_from_raw(raw_crop), metrics_crop, "(Crop Model)"),
            create_result_row(get_counts_from_raw(raw_base), metrics_base, "(Full Image Model)"),
            create_result_row(get_counts_from_raw(raw_crop_on_no_corners), metrics_crop_on_no_corners, "(Crop Model on No Corners)"),
            create_result_row(get_counts_from_raw(combined_raw), metrics_hybrid, "(Combined)"),
        ]
        return results
    finally:
        if cleanup_path: os.remove(cleanup_path)

def run_standard_kfold(exp_config, data_dir_override=None, csv_file_override=None):
    print(f"--- Running STANDARD K-Fold Evaluation for: {exp_config['group1']} / {exp_config['group2']} ---")
    temp_config_path, cleanup_path = None, None
    try:
        temp_config_path, cleanup_path = create_temp_config_if_needed(
            exp_config['config'], data_dir_override, csv_file_override
        )
        kfold_dir = exp_config['kfold_dir']
        model_paths = sorted(glob.glob(os.path.join(kfold_dir, "fold_*_best_final.pth")))
        k_folds = len(model_paths)
        if k_folds == 0: raise FileNotFoundError(f"No model files found in {kfold_dir}")
        print(f"Inferred {k_folds} folds.")
        
        with open(temp_config_path, 'r') as file: config = yaml.safe_load(file)
        
        csv_to_read = csv_file_override if csv_file_override else config['csv_file']
        output_type, df = config['model']['output_type'], pd.read_csv(csv_to_read)
        
        df = df[~df["dataset"].isin(["private", ])].copy()

        # Calculate total counts for the entire validation dataset
        task_counts = {
            'Blur_N': int(df['blur'].notna().sum()),
            'Noise_N': int(df['noise'].notna().sum()),
            'Exposure_N': int(df['exposure'].notna().sum())
        }
        
        kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        aggregated_metrics = defaultdict(lambda: defaultdict(list))
        for fold_num, (model_path, (_, val_indices)) in enumerate(zip(model_paths, kf.split(df))):
            val_df_fold = df.iloc[val_indices]
            temp_csv_path = os.path.join(kfold_dir, f"temp_val_data_fold_{fold_num + 1}.csv")
            val_df_fold.to_csv(temp_csv_path, index=False)
            args = { "model_path": model_path, "config": temp_config_path, "csv_path": temp_csv_path, 
                     "use_full_csv": True, "batch_size": 64, 
                     "generate_plots": exp_config.get('generate_plots', True) }
            metrics, _, _ = run_inference(args)
            for task, task_metrics in metrics.items():
                for key, value in task_metrics.items():
                    if value is not None: aggregated_metrics[task][key].append(value)
            os.remove(temp_csv_path)
            
        processed = process_metrics(aggregated_metrics, is_kfold=True, output_type=output_type)
        final_result = {**task_counts, **processed}
        final_result['Type'] = exp_config['group1']
        final_result['Tasks'] = str(exp_config['group2'])
        return [final_result]
    finally:
        if cleanup_path: os.remove(cleanup_path)


def run_hybrid_kfold(exp_config, data_dir_override=None, csv_file_override=None):
    print(f"--- Running HYBRID K-Fold Evaluation for: {exp_config['group1']} / {exp_config['group2']} ---")
    temp_config_path, cleanup_path = None, None
    try:
        temp_config_path, cleanup_path = create_temp_config_if_needed(
            exp_config['config'], data_dir_override, csv_file_override
        )
        crop_dir, base_dir = exp_config['kfold_dir'], exp_config['hybrid_base_dir']
        crop_model_paths = sorted(glob.glob(os.path.join(crop_dir, "fold_*_best_final.pth")))
        base_model_paths = sorted(glob.glob(os.path.join(base_dir, "fold_*_best_final.pth")))
        k_folds = len(crop_model_paths)
        if k_folds == 0 or k_folds != len(base_model_paths): raise FileNotFoundError(f"Mismatched models in dirs.")
        print(f"Inferred {k_folds} folds for hybrid evaluation.")

        with open(temp_config_path, 'r') as file: config = yaml.safe_load(file)
        
        csv_to_read = csv_file_override if csv_file_override else config['csv_file']
        output_type, df = config['model']['output_type'], pd.read_csv(csv_to_read)
        
        df = df[~df["dataset"].isin(["private", ])].copy()
        if 'has_corners' not in df.columns:
            raise ValueError("'has_corners' column is required for hybrid k-fold evaluation but not found in CSV.")

        # --- KEY LOGIC FOR FILTERED COUNTS ---
        # Explicitly create filtered dataframes to derive accurate counts for each subset.
        df_with_corners = df[df['has_corners'] == True]
        df_without_corners = df[df['has_corners'] == False]
        def get_df_counts(subset_df):
            return {
                'Blur_N': int(subset_df['blur'].notna().sum()),
                'Noise_N': int(subset_df['noise'].notna().sum()),
                'Exposure_N': int(subset_df['exposure'].notna().sum())
            }
        counts_crop = get_df_counts(df_with_corners)
        counts_base = get_df_counts(df_without_corners)
        counts_hybrid = get_df_counts(df)
        # --- END OF KEY LOGIC ---

        kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        agg_crop, agg_base, agg_hybrid, agg_crop_on_no_corners = (defaultdict(lambda: defaultdict(list)) for _ in range(4))

        for fold_num, (crop_path, base_path, (_, val_indices)) in enumerate(zip(crop_model_paths, base_model_paths, kf.split(df))):
            print(f"--- Processing Fold {fold_num + 1}/{k_folds} ---")
            val_df_fold = df.iloc[val_indices]
            temp_csv_path = os.path.join(crop_dir, f"temp_val_data_fold_{fold_num + 1}.csv")
            val_df_fold.to_csv(temp_csv_path, index=False)
            common_args = {"config": temp_config_path, "csv_path": temp_csv_path, "use_full_csv": True, 
                           "batch_size": 64, "generate_plots": exp_config.get('generate_plots', False) }
            
            # Run all three inferences
            _, raw_crop, _ = run_inference({**common_args, "model_path": crop_path, "corner_filter": "with_corners"})
            _, raw_base, _ = run_inference({**common_args, "model_path": base_path, "corner_filter": "without_corners"})
            metrics_crop_on_no_corners, _, _ = run_inference({**common_args, "model_path": crop_path, "corner_filter": "without_corners"})
            os.remove(temp_csv_path)

            # Aggregate metrics for all four cases
            all_tasks_fold = set(raw_crop.keys()) | set(raw_base.keys()) | set(metrics_crop_on_no_corners.keys())
            for task in all_tasks_fold:
                for key, val in calculate_and_print_summary({task: raw_crop.get(task, {})}, output_type).get(task, {}).items(): agg_crop[task][key].append(val)
                for key, val in calculate_and_print_summary({task: raw_base.get(task, {})}, output_type).get(task, {}).items(): agg_base[task][key].append(val)
                for key, val in metrics_crop_on_no_corners.get(task, {}).items(): agg_crop_on_no_corners[task][key].append(val)
                combined_raw = {'preds': raw_crop.get(task, {}).get('preds', []) + raw_base.get(task, {}).get('preds', []), 'labels': raw_crop.get(task, {}).get('labels', []) + raw_base.get(task, {}).get('labels', [])}
                for key, val in calculate_and_print_summary({task: combined_raw}, output_type).get(task, {}).items(): agg_hybrid[task][key].append(val)

        # Process metrics, passing the correct pre-calculated counts for each case.
        def create_kfold_result_row(counts, agg_metrics, model_type_suffix):
            processed = {**counts, **process_metrics(agg_metrics, True, output_type)}
            processed['Type'] = f"{exp_config['group1']} {model_type_suffix}"
            processed['Tasks'] = str(exp_config['group2'])
            return processed
        
        results = [
            create_kfold_result_row(counts_crop, agg_crop, "(Crop Model)"),
            create_kfold_result_row(counts_base, agg_base, "(Full Image Model)"),
            create_kfold_result_row(counts_base, agg_crop_on_no_corners, "(Crop Model on No Corners)"),
            create_kfold_result_row(counts_hybrid, agg_hybrid, "(Combined)"),
        ]
        return results
    finally:
        if cleanup_path: os.remove(cleanup_path)

def main():
    # --- NEW: Argument Parsing ---
    data_dir_override = None
    csv_file_override = None
    if len(sys.argv) == 3:
        data_dir_override = sys.argv[1]
        csv_file_override = sys.argv[2]
        print("="*60)
        print("COMMAND-LINE OVERRIDE DETECTED")
        print(f"Image Folder : {data_dir_override}")
        print(f"Dataset CSV  : {csv_file_override}")
        print("These paths will be used for ALL experiments in this run.")
        print("="*60)
    elif len(sys.argv) > 1:
        print(f"Usage: python {sys.argv[0]} [<image_folder_path> <dataset_csv_path>]")
        print("Error: Please provide both the image folder and the CSV path, or no arguments at all.")
        sys.exit(1)
    else:
        print("Running with paths defined in individual experiment config files.")
    # --- END NEW ---

    all_sheets = {}
    try:
        all_sheets = pd.read_excel(EXCEL_FILE, sheet_name=None)
        print(f"Loaded existing results from '{EXCEL_FILE}'.")
    except FileNotFoundError:
        print(f"'{EXCEL_FILE}' not found. A new file will be created.")

    for i, exp in enumerate(experiments_to_run):
        print(f"\n\n{'='*30} RUNNING EXPERIMENT {i+1}/{len(experiments_to_run)} {'='*30}")
        try:
            results_list = []
            is_kfold = "kfold_dir" in exp
            is_hybrid = "hybrid_base_model" in exp or "hybrid_base_dir" in exp
            
            # Pass overrides to the appropriate function
            run_args = {
                "exp_config": exp,
                "data_dir_override": data_dir_override,
                "csv_file_override": csv_file_override
            }

            if is_kfold and is_hybrid:         results_list = run_hybrid_kfold(**run_args)
            elif is_kfold and not is_hybrid:    results_list = run_standard_kfold(**run_args)
            elif not is_kfold and is_hybrid:    results_list = run_hybrid_single(**run_args)
            elif not is_kfold and not is_hybrid:results_list = run_standard_single(**run_args)

            sheet_name = get_sheet_name(exp['split_type'], is_kfold)
            if sheet_name not in all_sheets: all_sheets[sheet_name] = pd.DataFrame()
            df = all_sheets[sheet_name]

            for result_row in results_list:
                if 'Type' in df.columns and 'Tasks' in df.columns:
                    mask = (df['Type'] == result_row['Type']) & (df['Tasks'] == result_row['Tasks'])
                    if mask.any(): df = df[~mask]
                new_row_df = pd.DataFrame([result_row])
                df = pd.concat([df, new_row_df], ignore_index=True)
            
            all_sheets[sheet_name] = df
            print(f"Successfully processed and queued results for sheet '{sheet_name}'.")

        except Exception as e:
            print(f"\n!!!!!! ERROR processing experiment '{exp.get('group1', 'N/A')}/{exp.get('group2', 'N/A')}' !!!!!!")
            print(f"Error: {e}"); traceback.print_exc()

    print(f"\nSaving all results to '{EXCEL_FILE}'...")
    with pd.ExcelWriter(EXCEL_FILE, engine='xlsxwriter') as writer:
        for sheet_name, df in all_sheets.items():
            if df.empty: continue
            
            # Define the desired column order
            count_cols = ['Blur_N', 'Noise_N', 'Exposure_N']
            id_cols = ['Type', 'Tasks']
            
            # Filter for columns that actually exist in the DataFrame to avoid errors
            existing_count_cols = [c for c in count_cols if c in df.columns]
            existing_id_cols = [c for c in id_cols if c in df.columns]
            
            metric_cols = [col for col in df.columns if col not in existing_count_cols + existing_id_cols]
            
            # Assemble the final sorted list of columns
            final_col_order = existing_count_cols + existing_id_cols + sorted(metric_cols)
            df_sorted = df[final_col_order]

            df_sorted.to_excel(writer, sheet_name=sheet_name, index=False)
            worksheet = writer.sheets[sheet_name]
            workbook = writer.book
            percent_format = workbook.add_format({'num_format': '0.00%'})
            for i, col_name in enumerate(df_sorted.columns):
                if 'ACC' in col_name: worksheet.set_column(i, i, 15, percent_format)
            worksheet.autofit()
    print("Save complete.")

if __name__ == "__main__":
    main()