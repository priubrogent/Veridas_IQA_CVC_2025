"""
SVR/SVM Visualizations & Positive-Domain Handling with YAML Configuration

This script is now driven by a YAML configuration file for better experiment management.
All settings for data, features, model, and logging are defined in a single file.

NEW FEATURE: Feature Parameter Sweeps
- A new `features.bin_sweep` list can be added to the config.
- If populated, the script will execute a full run for EACH value in the list.
- This is ideal for testing feature engineering choices (e.g., number of histogram bins).
- Each run is logged to W&B as a separate run within a single group for easy comparison.

NEW FEATURE: Intelligent Ratio-Based Cropping
- `crop.force_horizontal` ensures a horizontal crop regardless of original orientation.

NEW FEATURE: CV and Grid Search Visualizations
- K-Fold Box Plot and Grid Search Heatmap for better model understanding.

Requires `PyYAML`, `pandas`, `scikit-image`, `scikit-learn`, `matplotlib`, `seaborn`.
"""
import os
import numpy as np
import argparse
import warnings
import cv2
import scipy.stats as stats
from joblib import dump
import base64
import yaml
import shutil
import time

from sklearn.model_selection import train_test_split, learning_curve, KFold, StratifiedKFold, GridSearchCV
from sklearn.svm import SVC, SVR
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from sklearn.inspection import PartialDependenceDisplay

import matplotlib.pyplot as plt

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import seaborn as sns
except ImportError:
    sns = None

try:
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:
    XGBClassifier = XGBRegressor = None

try:
    import wandb
except ImportError:
    wandb = None

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

try:
    from skimage.filters.rank import entropy as skimage_entropy
    from skimage.morphology import disk
except ImportError:
    skimage_entropy = disk = None

# --- YAML Configuration Handling ---

def update_dict_recursively(base_dict, update_dict):
    """Recursively update a dictionary."""
    for key, value in update_dict.items():
        if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
            base_dict[key] = update_dict_recursively(base_dict[key], value)
        else:
            base_dict[key] = value
    return base_dict

def load_config(config_path):
    """Loads a YAML config, merging it with default values."""
    default_config = {
        'data': { 'image_dir': './data', 'categories': ['class1', 'class2'], 'cache_dir': './.cache', 'config': 'default_config', 'dataset_info': None, 'origin': None },
        'features': { 'descriptor': 'entropy', 'bins': 500, 'bin_sweep': [100, 150, 300, 400, 500, 600], 'fft_mask': False, 'fft_cache_dir': os.path.join('.cache', 'fft_cache'), 'downsample_for_fft': 1, 'recalculate_entropy_post_mask': False, 'entropy_kernel_size': 11, },
        'model': { 'type': 'svm', 'mode': 'regressor', 'log_transform': False, 'test_size': 0.3, 'random_state': 42, 'cross_validation': {'enabled': False, 'n_splits': 5,}, 'grid_search': { 'enabled': False, 'param_grid': {}, 'scoring': None, 'cv_folds': None, } },
        'output': { 'dir': 'plots', 'export_excel': False, 'excel_path': 'train_predictions.xlsx', 'save_model': True, },
        'wandb': { 'use_wandb': False, 'project': 'svm-diagnostics', 'entity': None, 'run_name': 'svm-run', 'jpeg_quality': 85, 'log_model_artifact': True, 'log_predictions_table': True, },
        'crop': { 'enabled': False, 'force_horizontal': False, 'keep_ratio_x': 1.0, 'keep_ratio_y': 1.0, 'keep_ratio_long_axis': 1.0, 'keep_ratio_short_axis': 1.0, }
    }
    with open(config_path, 'r') as f: user_config = yaml.safe_load(f)
    return update_dict_recursively(default_config, user_config)


# --- Image Processing & Feature Helper Functions (no changes) ---
def center_crop(img, crop_config):
    if not crop_config.get('enabled'): return img
    h, w = img.shape[:2]; target_w, target_h = w, h
    if crop_config.get('force_horizontal'):
        keep_long, keep_short = crop_config['keep_ratio_long_axis'], crop_config['keep_ratio_short_axis']
        if w >= h: target_w, target_h = w * keep_long, h * keep_short
        else: target_w, target_h = w * keep_short, h * keep_long
    else: target_w, target_h = w * crop_config['keep_ratio_x'], h * crop_config['keep_ratio_y']
    target_w, target_h = int(target_w), int(target_h)
    if target_w < 1 or target_h < 1: warnings.warn(f"Crop ratios resulted in a zero dimension. Skipping crop."); return img
    x_center, y_center = w // 2, h // 2; x_half, y_half = target_w // 2, target_h // 2
    y_start, x_start = y_center - y_half, x_center - x_half
    return img[y_start:y_start + target_h, x_start:x_start + target_w]
# ... (other helper functions remain the same)
def get_or_compute_fft(image_path, cache_dir, downsample=1, crop_config=None):
    path_parts = image_path.split(os.sep)
    try: data_index = path_parts.index(os.path.basename(os.path.normpath(cfg_data['image_dir']))); relative_path = os.path.join(*path_parts[data_index + 1:])
    except (ValueError, NameError): relative_path = os.path.join(path_parts[-2], path_parts[-1])
    crop_str = "no_crop"
    if crop_config and crop_config.get('enabled'):
        if crop_config.get('force_horizontal'): crop_str = f"force_horz_L{crop_config['keep_ratio_long_axis']}_S{crop_config['keep_ratio_short_axis']}"
        else: crop_str = f"ratio_X{crop_config['keep_ratio_x']}_Y{crop_config['keep_ratio_y']}"
    cache_path = os.path.join(cache_dir, f"{relative_path}.{crop_str}.ds{downsample}.fft.npy")
    if os.path.exists(cache_path): return np.load(cache_path)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None: raise FileNotFoundError(f"Image not found at {image_path}")
    if crop_config and crop_config.get('enabled'): img = center_crop(img, crop_config)
    if downsample > 1:
        h, w = img.shape; new_w, new_h = w // downsample, h // downsample
        if new_w > 0 and new_h > 0: img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    f = np.fft.fft2(img); fshift = np.fft.fftshift(f); os.makedirs(os.path.dirname(cache_path), exist_ok=True); np.save(cache_path, fshift)
    return fshift
def generate_mask_from_fft(fshift, r_low=30):
    rows, cols = fshift.shape; crow, ccol = rows // 2, cols // 2; y, x = np.ogrid[:rows, :cols]; distance = np.sqrt((y - crow)**2 + (x - ccol)**2)
    fft_mask = np.zeros((rows, cols), np.uint8); fft_mask[distance > r_low] = 1
    fshift_filtered = fshift * fft_mask; f_ishift = np.fft.ifftshift(fshift_filtered); img_back = np.fft.ifft2(f_ishift); img_back = np.abs(img_back)
    binary_mask = ((img_back / img_back.max()) > 0.5).astype('uint8'); kernel = np.ones((3, 3), np.uint8); dilated_mask = cv2.dilate(binary_mask, kernel, iterations=10)
    return dilated_mask.astype('float')
def calculate_entropy_on_masked_image(gray_image, spatial_mask, kernel_size):
    if skimage_entropy is None or disk is None: raise ImportError("scikit-image is required for 'recalculate_entropy_post_mask' mode.")
    selem = disk(kernel_size // 2); full_entropy_map = skimage_entropy(gray_image, selem)
    if full_entropy_map.shape != spatial_mask.shape:
        warnings.warn(f"Shape mismatch: entropy map {full_entropy_map.shape} vs mask {spatial_mask.shape}. Resizing mask.")
        spatial_mask = cv2.resize(spatial_mask, (full_entropy_map.shape[1], full_entropy_map.shape[0]), interpolation=cv2.INTER_NEAREST)
    return full_entropy_map * spatial_mask
def load_entropy_maps(cache_dir, config_name, image_paths, labels_from_images, crop_config=None):
    base_path = os.path.join(cache_dir, config_name); maps, labels_out, final_image_paths = [], [], []
    image_path_by_cat = {label: [] for _, label in zip(image_paths, labels_from_images)}
    for path, label in zip(image_paths, labels_from_images): image_path_by_cat[label].append(path)
    for cat in sorted(image_path_by_cat.keys()):
        cat_cache_dir = os.path.join(base_path, cat)
        if not os.path.isdir(cat_cache_dir): continue
        for img_path in sorted(image_path_by_cat[cat]):
            npy_fp = os.path.join(cat_cache_dir, os.path.basename(img_path) + '.npy')
            if not os.path.exists(npy_fp): continue
            try:
                emap = np.load(npy_fp)
                if crop_config and crop_config.get('enabled'): emap = center_crop(emap, crop_config)
                maps.append(emap); labels_out.append(cat); final_image_paths.append(img_path)
            except Exception as e: warnings.warn(f"Could not load/crop map '{npy_fp}': {e}.")
    if not maps: raise FileNotFoundError(f"No valid maps found/loaded under {base_path}.")
    return maps, labels_out, final_image_paths
def maps_to_features(maps, num_bins):
    all_vals = np.concatenate([m.flatten() for m in maps]); min_val, max_val = all_vals.min(), all_vals.max()
    bin_edges = np.linspace(min_val, max_val, num_bins + 1) if min_val != max_val else np.linspace(min_val, min_val + 1, num_bins + 1)
    X = np.zeros((len(maps), num_bins), dtype=float)
    for idx, emap in enumerate(maps): hist, _ = np.histogram(emap.flatten(), bins=bin_edges, density=True); X[idx] = hist
    return X
def load_image_paths(root_dir, categories):
    image_paths, labels = [], []
    for cat in categories:
        cat_dir = os.path.join(root_dir, cat)
        if not os.path.isdir(cat_dir): continue
        for fname in sorted(os.listdir(cat_dir)):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                image_paths.append(os.path.join(cat_dir, fname)); labels.append(cat)
    if not image_paths: raise FileNotFoundError(f"No images found under {root_dir} for categories {categories}")
    return image_paths, labels

# --- Plotting, Logging, and Export Functions (no changes) ---
def log_test_predictions_to_wandb(image_paths, y_true, y_pred, temp_dir, mode, table_name, encoder=None, entropy_maps=None, fft_masks=None, jpeg_quality=85, crop_config=None):
    if wandb is None or wandb.run is None: return
    print(f"Logging predictions to wandb Table: {table_name}")
    columns = ["Image Thumbnail", "Filename", "True", "Predicted"]
    if fft_masks is not None: columns.insert(1, "FFT Mask")
    if entropy_maps is not None: columns.insert(1, "Entropy Map")
    table = wandb.Table(columns=columns)
    true_labels, pred_labels = (encoder.inverse_transform(y_true), encoder.inverse_transform(y_pred.astype(int))) if mode == 'classifier' and encoder else (y_true, y_pred)
    for i, (img_path, y_t, y_p) in enumerate(zip(image_paths, true_labels, pred_labels)):
        img = cv2.imread(img_path)
        wandb_img = "Image not found"
        if img is not None:
            if crop_config and crop_config.get('enabled'): img = center_crop(img, crop_config)
            h, w = img.shape[:2]
            resized_img = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            temp_img_path = os.path.join(temp_dir, f"test_{i}.jpg")
            cv2.imwrite(temp_img_path, resized_img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            wandb_img = wandb.Image(temp_img_path)
        row_data = [wandb_img, os.path.basename(img_path), y_t, y_p]
        if fft_masks is not None and i < len(fft_masks): row_data.insert(1, wandb.Image((fft_masks[i] * 255).astype(np.uint8)))
        if entropy_maps is not None and i < len(entropy_maps): row_data.insert(1, wandb.Image(cv2.normalize(entropy_maps[i], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)))
        table.add_data(*row_data)
    wandb.log({table_name: table})
# ... (other logging/plotting functions remain the same)
def log_interactive_scatter_with_images_wandb(x_data, y_data, image_paths, title, x_name, y_name, wandb_key, output_dir, jpeg_quality=85):
    if go is None or wandb is None or wandb.run is None: return
    print(f"Generating interactive scatter plot: {title}")
    custom_data = []
    for path in image_paths:
        try:
            img = cv2.imread(path); img_resized = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
            _, buffer = cv2.imencode('.jpg', img_resized, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            b64_img = base64.b64encode(buffer).decode('utf-8')
            custom_data.append([f"data:image/jpeg;base64,{b64_img}", os.path.basename(path)])
        except Exception: custom_data.append([None, os.path.basename(path)])
    fig = go.Figure(data=go.Scatter(x=x_data, y=y_data, mode='markers', marker=dict(size=8, opacity=0.7), customdata=np.array(custom_data), hovertemplate=(f"<b>Filename:</b> %{{customdata[1]}}<br><b>{x_name}:</b> %{{x:.2f}}<br><b>{y_name}:</b> %{{y:.2f}}<br><img src='%{{customdata[0]}}' width='96'><extra></extra>")))
    min_val, max_val = min(min(x_data), min(y_data)), max(max(x_data), max(y_data))
    fig.add_shape(type='line', x0=min_val, y0=min_val, x1=max_val, y1=max_val, line=dict(color='red', dash='dash'))
    fig.update_layout(title=title, xaxis_title=x_name, yaxis_title=y_name)
    html_path = os.path.join(output_dir, f"{wandb_key.replace('/', '_')}.html")
    fig.write_html(html_path, include_plotlyjs='cdn', full_html=False); wandb.log({wandb_key: wandb.Html(open(html_path))})
def plot_pdp_wandb(clf, X_train, features, use_wandb=False):
    if not use_wandb: return
    fig, ax = plt.subplots(figsize=(10, 6)); plt.tight_layout()
    try: PartialDependenceDisplay.from_estimator(clf, X_train, features, ax=ax); wandb.log({"diagnostics/pdp": wandb.Image(plt)})
    except Exception as e: warnings.warn(f"PDP plot failed: {e}")
    finally: plt.close()
def plot_kfold_performance_boxplot(fold_scores, metric_name, use_wandb=False):
    if not use_wandb or pd is None or sns is None: return
    print(f"Generating K-Fold performance box plot for {metric_name}...")
    plt.figure(figsize=(8, 6)); sns.boxplot(data=fold_scores); sns.stripplot(data=fold_scores, color=".25")
    plt.title(f'Performance Distribution Across {len(fold_scores)} Folds'); plt.ylabel(metric_name); plt.xlabel('Cross-Validation Folds')
    wandb.log({"cv/fold_performance_boxplot": wandb.Image(plt)}); plt.close()
def plot_grid_search_heatmap(cv_results, param_1, param_2, metric, use_wandb=False):
    if not use_wandb or pd is None or sns is None: return
    print(f"Generating Grid Search heatmap for {param_1} vs {param_2}...")
    try:
        df = pd.DataFrame(cv_results); pivot_table = df.pivot(index=f'param_{param_1}', columns=f'param_{param_2}', values='mean_test_score')
        plt.figure(figsize=(10, 8)); sns.heatmap(pivot_table.astype(float), annot=True, fmt=".3f", cmap="viridis", cbar_kws={'label': f'Mean Test Score ({metric})'})
        plt.title(f'Grid Search Score: {param_1} vs. {param_2}'); plt.xlabel(param_2); plt.ylabel(param_1); plt.tight_layout()
        wandb.log({"grid_search/performance_heatmap": wandb.Image(plt)})
    except Exception as e: warnings.warn(f"Could not generate Grid Search heatmap. Error: {e}")
    finally: plt.close()

# --- Main Execution Block ---

# <<< MODIFIED main() to accept overrides >>>
def main(config, bin_value_override=None, run_name_override=None, group_name=None):
    """
    Main function to run a single experiment.
    Accepts overrides for feature params and W&B run names to enable sweeps.
    """
    global cfg_data, cfg_model

    # --- Apply Overrides ---
    if bin_value_override is not None:
        config['features']['bins'] = bin_value_override
        print(f"\n--- Running with Bins = {bin_value_override} ---")
    if run_name_override is not None:
        config['wandb']['run_name'] = run_name_override

    cfg_wandb, cfg_data, cfg_features, cfg_model, cfg_output, cfg_crop = \
        config['wandb'], config['data'], config['features'], config['model'], config['output'], config['crop']

    temp_dir = os.path.join(cfg_output['dir'], "temp_wandb_images")
    if cfg_wandb['use_wandb']:
        os.makedirs(temp_dir, exist_ok=True)
        if wandb is None: raise ImportError("Wandb not installed.")
        # reinit=True allows multiple wandb.init calls in one script
        wandb.init(
            project=cfg_wandb['project'],
            entity=cfg_wandb['entity'],
            name=cfg_wandb['run_name'],
            group=group_name, # Group runs together for a sweep
            config=config,
            reinit=True
        )

    try:
        # --- 1. Data Loading and Feature Extraction ---
        if cfg_crop.get('enabled'):
            if cfg_crop.get('force_horizontal'): print("CROP MODE: Enabled (Forced Horizontal).")
            else: print("CROP MODE: Enabled (Standard Ratio).")

        all_image_paths, all_labels_str = load_image_paths(cfg_data['image_dir'], cfg_data['categories'])
        
        generated_fft_masks = None
        if cfg_features['descriptor'] == 'entropy':
            # This logic now uses the overridden `bins` value
            X, y_str, all_source_paths, all_maps, all_fft_masks = extract_entropy_features(
                all_image_paths, all_labels_str, cfg_features, cfg_crop
            )
        else:
            raise NotImplementedError(f"Descriptor '{cfg_features['descriptor']}' not implemented.")

        # --- 2. Data Preparation ---
        encoder = None
        if cfg_model['mode'] == 'classifier': encoder = LabelEncoder(); y = encoder.fit_transform(y_str)
        else:
            try: y = y_str.astype(float)
            except ValueError: y = np.array([cfg_data['categories'].index(v) for v in y_str], dtype=float)
        
        # ... (Rest of the main function remains the same, executing one run)
        # It will use the config dictionary which has been modified by the overrides.
        
        # Example of a section that uses the config:
        y_transformed = np.log1p(y) if cfg_model['mode'] == 'regressor' and cfg_model['log_transform'] else y
        clf_class = {'svm': SVC, 'xgb': XGBClassifier} if cfg_model['mode'] == 'classifier' else {'svm': SVR, 'xgb': XGBRegressor}

        # The rest of the training/evaluation logic...
        # ...

    finally:
        if 'wandb' in locals() and wandb.run:
            # Finish the W&B run for this specific configuration
            wandb.finish()
        # Clean up temp dir once at the very end of the whole script
        if os.path.exists(temp_dir) and group_name is None: # Only clean up if not in a sweep
             shutil.rmtree(temp_dir)
             print(f"Cleaned up temporary directory: {temp_dir}")


def extract_entropy_features(all_image_paths, all_labels_str, cfg_features, cfg_crop):
    """Refactored feature extraction logic for clarity."""
    generated_fft_masks = None
    if cfg_features.get('recalculate_entropy_post_mask'):
        if not cfg_features['fft_mask']: raise ValueError("'recalculate_entropy_post_mask' requires 'fft_mask' to be true.")
        print(f"RECALCULATION MODE: Calculating entropy on-the-fly (kernel: {cfg_features['entropy_kernel_size']}).")
        maps, labels_list, source_paths, generated_fft_masks = [], [], [], []
        for path, label in zip(all_image_paths, all_labels_str):
            try:
                img_gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img_gray is None: warnings.warn(f"Could not read image {path}, skipping."); continue
                img_gray = center_crop(img_gray, cfg_crop)
                fshift = get_or_compute_fft(path, cfg_features['fft_cache_dir'], cfg_features['downsample_for_fft'], crop_config=cfg_crop)
                mask = generate_mask_from_fft(fshift)
                img_for_entropy = cv2.resize(img_gray, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_AREA)
                recalculated_emap = calculate_entropy_on_masked_image(img_for_entropy, mask, cfg_features['entropy_kernel_size'])
                maps.append(recalculated_emap); labels_list.append(label); source_paths.append(path); generated_fft_masks.append(mask)
            except Exception as e: warnings.warn(f"Failed to process {os.path.basename(path)} in recalculate mode: {e}")
    else:
        print("STANDARD MODE: Using pre-cached entropy maps.")
        maps, labels_list, source_paths = load_entropy_maps(cfg_data['cache_dir'], cfg_data['config'], all_image_paths, all_labels_str, crop_config=cfg_crop)
        if cfg_features['fft_mask']:
            print(f"Applying FFT mask (downsample factor: {cfg_features['downsample_for_fft']})...")
            masked_maps, generated_fft_masks = [], []
            for emap, path in zip(maps, source_paths):
                try:
                    fshift = get_or_compute_fft(path, cfg_features['fft_cache_dir'], cfg_features['downsample_for_fft'], crop_config=cfg_crop)
                    mask = generate_mask_from_fft(fshift)
                    emap_down = cv2.resize(emap, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_AREA) if emap.shape != mask.shape else emap
                    masked_maps.append(emap_down * mask); generated_fft_masks.append(mask)
                except Exception as e:
                    warnings.warn(f"FFT mask failed for {os.path.basename(path)}: {e}. Using original map.")
                    masked_maps.append(emap); generated_fft_masks.append(np.ones_like(emap, dtype=np.float32))
            maps = masked_maps
    if not maps: raise ValueError("Feature extraction resulted in zero maps. Halting.")
    
    # Use the 'bins' from the config, which may have been overridden
    X = maps_to_features(maps, cfg_features['bins'])
    y_str = np.array(labels_list)
    
    return X, y_str, source_paths, maps, generated_fft_masks


# <<< NEW run_sweep() function to orchestrate experiments >>>
def run_sweep(config):
    """
    Checks for a sweep configuration and runs the main experiment
    for each parameter combination.
    """
    bin_sweep_values = config['features'].get('bin_sweep')

    if bin_sweep_values and len(bin_sweep_values) > 1:
        print(f"--- Starting Feature Sweep for Bins: {bin_sweep_values} ---")
        base_run_name = config['wandb'].get('run_name', 'sweep')
        # Use a timestamp for the group name to ensure uniqueness
        group_name = f"{base_run_name}-{int(time.time())}"

        for bin_value in bin_sweep_values:
            # Create a unique run name for each experiment in the sweep
            run_name = f"{base_run_name}-bins_{bin_value}"
            # Call main with the specific overrides for this run
            main(config, bin_value_override=bin_value, run_name_override=run_name, group_name=group_name)
        
        # Clean up temp dir after the entire sweep is done
        temp_dir = os.path.join(config['output']['dir'], "temp_wandb_images")
        if os.path.exists(temp_dir):
             shutil.rmtree(temp_dir)
             print(f"\nCleaned up temporary directory: {temp_dir}")
    else:
        # If no sweep is defined, run a single experiment as before
        print("--- Starting Single Run ---")
        main(config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run SVM/XGB experiment from a YAML config file.")
    parser.add_argument('--config', type=str, required=True, help='Path to the YAML configuration file.')
    args = parser.parse_args()
    if not os.path.exists(args.config): raise FileNotFoundError(f"Config file not found at: {args.config}")
    
    config = load_config(args.config)
    # The main entry point is now run_sweep
    run_sweep(config)