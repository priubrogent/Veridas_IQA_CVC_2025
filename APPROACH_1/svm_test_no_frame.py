"""
SVR/SVM Visualizations & Positive-Domain Handling with YAML Configuration

This script is now driven by a YAML configuration file for better experiment management.
All settings for data, features, model, and logging are defined in a single file.

NEW FEATURE: Intelligent Ratio-Based Cropping
- The `crop` configuration block has been enhanced.
- Cropping is now defined by a `keep_ratio` (e.g., 0.8 for 80%) instead of pixels.
- `crop.force_horizontal` (bool): If true, the crop is manipulated to always produce
  a horizontal-aspect-ratio output, regardless of original image orientation.
  - It uses `keep_ratio_long_axis` and `keep_ratio_short_axis` for this.
- If `force_horizontal` is false, it uses `keep_ratio_x` and `keep_ratio_y`
  for a standard centered ratio crop.

NEW FEATURE: CV and Grid Search Visualizations
- K-Fold Box Plot and Grid Search Heatmap for better model understanding.

NEW FEATURE: Custom Cost Function for XGBoost
- Added `new_cost: true` flag in model config to enable a custom objective.
- Uses a `penalty_matrix` to apply asymmetric costs to misclassifications.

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

# --- Custom XGBoost Objective ---
# Cost matrix: rows = true labels, cols = predicted labels
# Diagonal is 0 (correct prediction), off-diagonals are penalties
num_classes = 4
base = 2  # Exponential base, adjust as needed

penalty_matrix = np.zeros((num_classes, num_classes), dtype=int)

for i in range(num_classes):
    for j in range(num_classes):
        if i != j:
            distance = abs(j - i)
            penalty_matrix[i, j] = base ** distance

print("Penalty Matrix for Custom Cost Function:\n", penalty_matrix)

def sklearn_friendly_custom_objective(y_true, y_pred):
    """
    Corrected custom objective function for XGBoost's scikit-learn wrapper.

    - The gradient is weighted by the penalty matrix to penalize costly errors more.
    - The hessian is the standard, unweighted hessian for softmax to ensure
      that the learning process remains stable and learns from all samples.
    """
    if not hasattr(sklearn_friendly_custom_objective, "_has_checked_penalty_matrix"):
        if np.any(penalty_matrix < 0):
            warnings.warn("Custom objective warning: penalty_matrix contains negative values. This can lead to unexpected behavior.")
        sklearn_friendly_custom_objective._has_checked_penalty_matrix = True

    num_classes = penalty_matrix.shape[0]
    n_samples = y_true.shape[0]

    y_pred = y_pred.reshape(n_samples, num_classes)
    exp_pred = np.exp(y_pred - np.max(y_pred, axis=1, keepdims=True))
    prob = exp_pred / np.sum(exp_pred, axis=1, keepdims=True)

    grad = np.zeros_like(prob)
    hess = prob * (1.0 - prob)

    for i in range(n_samples):
        true_class = int(y_true[i])
        for k in range(num_classes):
            cost = penalty_matrix[true_class, k]
            indicator = 1.0 if k == true_class else 0.0
            grad[i, k] = cost * (prob[i, k] - indicator)
            
    return grad.ravel(), hess.ravel()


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
        'features': { 'descriptor': 'entropy', 'bins': 100, 'fft_mask': False, 'fft_cache_dir': os.path.join('.cache', 'fft_cache'), 'downsample_for_fft': 1, 'recalculate_entropy_post_mask': False, 'entropy_kernel_size': 11, },
        'model': { 'proba':True, 'type': 'svm', 'mode': 'regressor', 'log_transform': False, 'test_size': 0.3, 'random_state': 42, 'cross_validation': {'enabled': False, 'n_splits': 5,}, 'grid_search': { 'enabled': False, 'param_grid': {}, 'scoring': None, 'cv_folds': None, }, 'new_cost': False },
        'output': { 'dir': 'plots', 'export_excel': False, 'excel_path': 'train_predictions.xlsx', 'save_model': True, },
        'wandb': { 'use_wandb': False, 'project': 'svm-diagnostics', 'entity': None, 'run_name': None, 'jpeg_quality': 85, 'log_model_artifact': True, 'log_predictions_table': True, },
        'crop': {
            'enabled': False,
            'force_horizontal': False,
            'keep_ratio_x': 1.0,
            'keep_ratio_y': 1.0,
            'keep_ratio_long_axis': 0.4,
            'keep_ratio_short_axis': 0.3,
        }
    }
    with open(config_path, 'r') as f: user_config = yaml.safe_load(f)
    return update_dict_recursively(default_config, user_config)


# --- Image Processing & Feature Helper Functions ---
def center_crop(img, crop_config):
    """
    Crops the center of an image based on ratios.
    Can perform a standard ratio crop or force the output to be horizontal.
    """
    if not crop_config.get('enabled'):
        return img

    h, w = img.shape[:2]
    target_w, target_h = w, h

    if crop_config.get('force_horizontal'):
        keep_long = crop_config['keep_ratio_long_axis']
        keep_short = crop_config['keep_ratio_short_axis']
        if w >= h: target_w, target_h = w * keep_long, h * keep_short
        else: target_w, target_h = w * keep_short, h * keep_long
    else:
        target_w = w * crop_config['keep_ratio_x']
        target_h = h * crop_config['keep_ratio_y']

    target_w, target_h = int(target_w), int(target_h)
    if target_w < 1 or target_h < 1:
        warnings.warn(f"Crop ratios resulted in a zero or negative dimension ({target_w}x{target_h}). Skipping crop.")
        return img

    x_center, y_center = w // 2, h // 2
    x_half, y_half = target_w // 2, target_h // 2
    y_start, y_end = y_center - y_half, (y_center - y_half) + target_h
    x_start, x_end = x_center - x_half, (x_center - x_half) + target_w
    return img[y_start:y_end, x_start:x_end]

def get_or_compute_fft(image_path, cache_dir, downsample=1, crop_config=None):
    path_parts = image_path.split(os.sep)
    try: data_index = path_parts.index(os.path.basename(os.path.normpath(cfg_data['image_dir']))); relative_path = os.path.join(*path_parts[data_index + 1:])
    except (ValueError, NameError): relative_path = os.path.join(path_parts[-2], path_parts[-1])
    crop_str = "no_crop"
    if crop_config and crop_config.get('enabled'):
        if crop_config.get('force_horizontal'):
            crop_str = f"force_horz_L{crop_config['keep_ratio_long_axis']}_S{crop_config['keep_ratio_short_axis']}"
        else:
            crop_str = f"ratio_X{crop_config['keep_ratio_x']}_Y{crop_config['keep_ratio_y']}"

    cache_path = os.path.join(cache_dir, f"{relative_path}.{crop_str}.ds{downsample}.fft.npy")
    if os.path.exists(cache_path): return np.load(cache_path)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None: raise FileNotFoundError(f"Image not found at {image_path}")
    
    if crop_config and crop_config.get('enabled'):
        img = center_crop(img, crop_config)

    if downsample > 1:
        h, w = img.shape; new_w, new_h = w // downsample, h // downsample
        if new_w > 0 and new_h > 0: img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    f = np.fft.fft2(img); fshift = np.fft.fftshift(f); os.makedirs(os.path.dirname(cache_path), exist_ok=True); np.save(cache_path, fshift)
    return fshift

def generate_mask_from_fft(fshift, r_low=30):
    rows, cols = fshift.shape; crow, ccol = rows // 2, cols // 2; y, x = np.ogrid[:rows, :cols]; distance = np.sqrt((y - crow)**2 + (x - ccol)**2)
    fft_mask = np.zeros((rows, cols), np.uint8); fft_mask[distance > r_low] = 1
    fshift_filtered = fshift * fft_mask; f_ishift = np.fft.ifftshift(fshift_filtered); img_back = np.fft.ifft2(f_ishift); img_back = np.abs(img_back)
    binary_mask = ((img_back / img_back.max()) > 0.5).astype('uint8'); kernel = np.ones((3, 3), np.uint8); dilated_mask = cv2.dilate(binary_mask, kernel, iterations=50)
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
                if crop_config and crop_config.get('enabled'):
                    emap = center_crop(emap, crop_config)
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

# --- Plotting, Logging, and Export Functions ---
def plot_confusion_matrix_wandb(y_true, y_pred, class_names, use_wandb=False, normalize='true'):
    """Calculates, plots, and logs a normalized confusion matrix to W&B."""
    if not use_wandb:
        return
    print("Generating confusion matrix plot...")
    try:
        y_pred_int = y_pred.astype(int)
        cm = confusion_matrix(y_true, y_pred_int, normalize=normalize)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        disp.plot(ax=ax, cmap='Blues', xticks_rotation='vertical')
        plt.title('Normalized Confusion Matrix')
        plt.tight_layout()
        
        wandb.log({"eval/confusion_matrix": wandb.Image(plt)})
        print("Confusion matrix logged to W&B.")
    except Exception as e:
        warnings.warn(f"Could not generate or log confusion matrix plot. Error: {e}")
    finally:
        plt.close()

def log_test_predictions_to_wandb(image_paths, y_true, y_pred, temp_dir, mode, table_name, encoder=None, entropy_maps=None, fft_masks=None, y_probas=None, jpeg_quality=85, crop_config=None):
    if wandb is None or wandb.run is None: return
    print(f"Logging predictions to wandb Table: {table_name}")

    columns = ["Image Thumbnail", "Filename"]
    if entropy_maps is not None: columns.append("Entropy Map")
    if fft_masks is not None: columns.append("FFT Mask")
    columns.extend(["True", "Predicted"])

    prob_cols = []
    if y_probas is not None and mode == 'classifier' and encoder is not None:
        try:
            class_names = encoder.classes_
            prob_cols = [f"Prob({name})" for name in class_names]
            columns.extend(prob_cols)
        except Exception as e:
            warnings.warn(f"Could not add probability columns to W&B Table: {e}")
            y_probas = None

    table = wandb.Table(columns=columns)
    true_labels, pred_labels = (encoder.inverse_transform(y_true), encoder.inverse_transform(y_pred.astype(int))) if mode == 'classifier' and encoder else (y_true, y_pred)

    for i, (img_path, y_t, y_p) in enumerate(zip(image_paths, true_labels, pred_labels)):
        row_data = []

        img = cv2.imread(img_path)
        wandb_img = "Image not found"
        if img is not None:
            if crop_config and crop_config.get('enabled'): img = center_crop(img, crop_config)
            h, w = img.shape[:2]; thumb_w, thumb_h = 256, int(256 * h/w) if w > 0 else 256
            resized_img = cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
            temp_img_path = os.path.join(temp_dir, f"test_{i}.jpg"); cv2.imwrite(temp_img_path, resized_img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            wandb_img = wandb.Image(temp_img_path)
        row_data.append(wandb_img)
        row_data.append(os.path.basename(img_path))

        if "Entropy Map" in columns: row_data.append(wandb.Image(cv2.normalize(entropy_maps[i], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)) if entropy_maps and i < len(entropy_maps) else None)
        if "FFT Mask" in columns: row_data.append(wandb.Image((fft_masks[i] * 255).astype(np.uint8)) if fft_masks and i < len(fft_masks) else None)
        
        row_data.extend([y_t, y_p])

        if prob_cols and y_probas is not None and i < len(y_probas):
            row_data.extend([f"{p:.4f}" for p in y_probas[i]])
        
        table.add_data(*row_data)

    wandb.log({table_name: table})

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
    fig, ax = plt.subplots(figsize=(10, 6))
    try: 
        PartialDependenceDisplay.from_estimator(clf, X_train, features, ax=ax)
        plt.tight_layout()
        wandb.log({"diagnostics/pdp": wandb.Image(plt)})
    except Exception as e: warnings.warn(f"PDP plot failed: {e}")
    finally: plt.close()

def plot_kfold_performance_boxplot(fold_scores, metric_name, use_wandb=False):
    if not use_wandb or pd is None or sns is None: return
    print(f"Generating K-Fold performance box plot for {metric_name}...")
    plt.figure(figsize=(8, 6))
    try:
        sns.boxplot(data=fold_scores)
        sns.stripplot(data=fold_scores, color=".25")
        plt.title(f'Performance Distribution Across {len(fold_scores)} Folds')
        plt.ylabel(metric_name)
        plt.xlabel('Cross-Validation Folds')
        plt.tight_layout()
        wandb.log({"cv/fold_performance_boxplot": wandb.Image(plt)})
    except Exception as e:
        warnings.warn(f"Could not generate K-Fold boxplot. Error: {e}")
    finally:
        plt.close()

def plot_grid_search_heatmap(cv_results, param_1, param_2, metric, use_wandb=False):
    if not use_wandb or pd is None or sns is None: return
    print(f"Generating Grid Search heatmap for {param_1} vs {param_2}...")
    try:
        df = pd.DataFrame(cv_results)
        pivot_table = df.pivot(index=f'param_{param_1}', columns=f'param_{param_2}', values='mean_test_score')
        plt.figure(figsize=(10, 8))
        sns.heatmap(pivot_table.astype(float), annot=True, fmt=".3f", cmap="viridis", cbar_kws={'label': f'Mean Test Score ({metric})'})
        plt.title(f'Grid Search Score: {param_1} vs. {param_2}')
        plt.xlabel(param_2)
        plt.ylabel(param_1)
        plt.tight_layout()
        wandb.log({"grid_search/performance_heatmap": wandb.Image(plt)})
    except KeyError:
        warnings.warn(f"Could not generate Grid Search heatmap. One of the parameters ('{param_1}', '{param_2}') might not be in the cv_results. Check your 'param_grid' in the YAML config.")
    except Exception as e:
        warnings.warn(f"Could not generate Grid Search heatmap. Error: {e}")
    finally:
        plt.close()

# --- Main Execution Block ---

def main(config):
    global cfg_data, cfg_model
    cfg_wandb, cfg_data, cfg_features, cfg_model, cfg_output, cfg_crop = config['wandb'], config['data'], config['features'], config['model'], config['output'], config['crop']

    temp_dir = os.path.join(cfg_output['dir'], "temp_wandb_images")
    if cfg_wandb['use_wandb']:
        os.makedirs(temp_dir, exist_ok=True)
        if wandb is None: raise ImportError("Wandb not installed.")
        wandb.init(project=cfg_wandb['project'], entity=cfg_wandb['entity'], name=cfg_wandb['run_name'], config=config)

    try:
        # --- 1. Data Loading and Feature Extraction ---
        if cfg_crop.get('enabled'):
            print(f"CROP MODE: Enabled ({'Forced Horizontal' if cfg_crop.get('force_horizontal') else 'Standard Ratio'}).")

        all_image_paths, all_labels_str = load_image_paths(cfg_data['image_dir'], cfg_data['categories'])
        
        generated_fft_masks = None

        if cfg_features['descriptor'] == 'entropy':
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
            X, y_str, all_source_paths = maps_to_features(maps, cfg_features['bins']), np.array(labels_list), source_paths
            all_maps, all_fft_masks = maps, generated_fft_masks
        else:
            raise NotImplementedError(f"Descriptor '{cfg_features['descriptor']}' not implemented.")

        # --- 2. Data Preparation ---
        encoder = None
        if cfg_model['mode'] == 'classifier': 
            encoder = LabelEncoder()
            y = encoder.fit_transform(y_str)
        else:
            try: y = y_str.astype(float)
            except ValueError: y = np.array([cfg_data['categories'].index(v) for v in y_str], dtype=float)
        
        y_transformed = np.log1p(y) if cfg_model['mode'] == 'regressor' and cfg_model['log_transform'] else y
        clf_class = {'svm': SVC, 'xgb': XGBClassifier} if cfg_model['mode'] == 'classifier' else {'svm': SVR, 'xgb': XGBRegressor}
        
        # --- 3. Model Training and Evaluation ---
        probas_final_eval = None

        if cfg_model['grid_search']['enabled']:
            print("\n--- Running GridSearchCV for Hyperparameter Tuning ---")
            if not cfg_model['grid_search']['param_grid']: raise ValueError("Grid search is enabled, but 'param_grid' is not defined in the config.")
            
            base_clf_params = {'random_state': cfg_model['random_state']}
            if cfg_model['type'] == 'xgb' and cfg_model['mode'] == 'classifier' and cfg_model.get('new_cost'):
                print("INFO: Using custom penalty-based cost function for XGBoost base estimator.")
                if len(cfg_data['categories']) != penalty_matrix.shape[0]:
                    raise ValueError(f"Config Error: Number of categories ({len(cfg_data['categories'])}) must match penalty matrix dimension ({penalty_matrix.shape[0]}).")
                base_clf_params['objective'] = sklearn_friendly_custom_objective
            
            base_clf = clf_class[cfg_model['type']](**base_clf_params)
            cv_folds = cfg_model['grid_search'].get('cv_folds') or cfg_model['cross_validation']['n_splits']
            scoring = cfg_model['grid_search'].get('scoring') or ('accuracy' if cfg_model['mode'] == 'classifier' else 'r2')
            
            print(f"Using scoring metric: '{scoring}'")
            grid_search = GridSearchCV(estimator=base_clf, param_grid=cfg_model['grid_search']['param_grid'], cv=cv_folds, scoring=scoring, n_jobs=-1, verbose=2)
            grid_search.fit(X, y_transformed)

            print(f"\n--- Grid Search Results ---\nBest Score ({scoring}): {grid_search.best_score_:.4f}\nBest Parameters: {grid_search.best_params_}")
            if cfg_wandb['use_wandb']:
                wandb.log({'grid_search/best_score': grid_search.best_score_, 'grid_search/best_params': grid_search.best_params_})
                if pd: wandb.log({'grid_search/raw_results_table': wandb.Table(dataframe=pd.DataFrame(grid_search.cv_results_))})
                param_names = list(cfg_model['grid_search']['param_grid'].keys())
                if len(param_names) == 2: plot_grid_search_heatmap(grid_search.cv_results_, param_names[0], param_names[1], scoring, use_wandb=True)
            
            final_model = grid_search.best_estimator_
            
            print("\nEvaluating best model on a test split...")
            arrays_to_split = [X, y, all_source_paths] + ([all_maps] if all_maps else []) + ([all_fft_masks] if all_fft_masks else [])
            split_results = train_test_split(*arrays_to_split, test_size=cfg_model['test_size'], stratify=(y if cfg_model['mode']=='classifier' else None), random_state=cfg_model['random_state'])
            X_train, X_test, y_train, y_test, paths_train, paths_test = split_results[0:6]
            idx = 6
            maps_train, maps_test = (split_results[idx:idx+2] if all_maps else (None, None)); idx += 2 if all_maps else 0
            fft_masks_train, fft_masks_test = (split_results[idx:idx+2] if all_fft_masks else (None, None))
            
            if cfg_model['mode'] == 'classifier' and cfg_model['proba']:
                try: probas_final_eval = final_model.predict_proba(X_test); print("Successfully generated prediction probabilities for the test set.")
                except (AttributeError, NotImplementedError): warnings.warn(f"Model '{cfg_model['type']}' does not support predict_proba, or 'probability=True' was not set in grid search params. Skipping probability logging.")
                except Exception as e: warnings.warn(f"An error occurred during predict_proba: {e}. Skipping probability logging.")

            y_pred_raw = final_model.predict(X_test)
            y_pred_final = np.clip(np.expm1(y_pred_raw), 0, None) if cfg_model['mode'] == 'regressor' and cfg_model['log_transform'] else y_pred_raw
            y_final_eval, preds_final_eval, paths_final_eval, maps_final_eval, masks_final_eval = y_test, y_pred_final, paths_test, maps_test, fft_masks_test
            X_pdp = X_train
        else: # Not grid search
            fixed_params = {'random_state': cfg_model['random_state']}
            if cfg_model['type'] == 'svm' and cfg_model['mode'] == 'classifier':
                fixed_params['probability'] = cfg_model['proba']
            elif cfg_model['type'] == 'xgb' and cfg_model['mode'] == 'classifier' and cfg_model.get('new_cost'):
                print("INFO: Using custom penalty-based cost function for XGBoost.")
                if not XGBClassifier: raise ImportError("XGBoost is required when 'new_cost' is enabled.")
                if len(cfg_data['categories']) != penalty_matrix.shape[0]:
                    raise ValueError(f"Config Error: Number of categories ({len(cfg_data['categories'])}) must match penalty matrix dimension ({penalty_matrix.shape[0]}).")
                fixed_params['objective'] = sklearn_friendly_custom_objective

            if cfg_model['cross_validation']['enabled']:
                print(f"\n--- Running {cfg_model['cross_validation']['n_splits']}-Fold Cross-Validation ---")
                kfold = (StratifiedKFold if cfg_model['mode'] == 'classifier' else KFold)(n_splits=cfg_model['cross_validation']['n_splits'], shuffle=True, random_state=cfg_model['random_state'])
                oof_preds = np.zeros(len(y), dtype=int if cfg_model['mode'] == 'classifier' else float)
                fold_scores = []
                oof_probas = None
                if cfg_model['mode'] == 'classifier' and cfg_model['proba'] and encoder: oof_probas = np.zeros((len(y), len(encoder.classes_)), dtype=float)

                metric_name = 'Accuracy' if cfg_model['mode'] == 'classifier' else 'MSE'
                for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y)):
                    X_train, X_val, y_train_trans, y_val = X[train_idx], X[val_idx], y_transformed[train_idx], y[val_idx]
                    clf_fold = clf_class[cfg_model['type']](**fixed_params); clf_fold.fit(X_train, y_train_trans)
                    y_pred_raw = clf_fold.predict(X_val)

                    if oof_probas is not None:
                        try: oof_probas[val_idx] = clf_fold.predict_proba(X_val)
                        except Exception as e: warnings.warn(f"Could not get probabilities on fold {fold+1}: {e}. Disabling probability logging."); oof_probas = None 

                    y_pred_final = np.clip(np.expm1(y_pred_raw), 0, None) if cfg_model['mode'] == 'regressor' and cfg_model['log_transform'] else y_pred_raw
                    oof_preds[val_idx] = y_pred_final
                    
                    score = accuracy_score(y_val, y_pred_final.astype(int)) if cfg_model['mode'] == 'classifier' else mean_squared_error(y_val, y_pred_final)
                    print(f"-- Fold {fold+1}: {metric_name} = {score:.4f}")
                    fold_scores.append(score)
                
                print(f"\n--- CV Summary ---\nMean {metric_name}: {np.mean(fold_scores):.4f} (+/- {np.std(fold_scores):.4f})")
                if cfg_wandb['use_wandb']: plot_kfold_performance_boxplot(fold_scores, metric_name, use_wandb=True)
                
                probas_final_eval = oof_probas
                y_final_eval, preds_final_eval, paths_final_eval, maps_final_eval, masks_final_eval = y, oof_preds, all_source_paths, all_maps, all_fft_masks
                print("\nTraining final model on all data..."); final_model = clf_class[cfg_model['type']](**fixed_params); final_model.fit(X, y_transformed)
                X_pdp = X
            else: # Single split
                print("\n--- Running Single Train-Test Split ---")
                arrays_to_split = [X, y, all_source_paths] + ([all_maps] if all_maps else []) + ([all_fft_masks] if all_fft_masks else [])
                split_results = train_test_split(*arrays_to_split, test_size=cfg_model['test_size'], stratify=(y if cfg_model['mode']=='classifier' else None), random_state=cfg_model['random_state'])
                X_train, X_test, y_train, y_test, paths_train, paths_test = split_results[0:6]
                y_train_transformed = np.log1p(y_train) if cfg_model['mode'] == 'regressor' and cfg_model['log_transform'] else y_train
                final_model = clf_class[cfg_model['type']](**fixed_params); final_model.fit(X_train, y_train_transformed)
                
                if cfg_model['mode'] == 'classifier' and cfg_model['proba']:
                    try: probas_final_eval = final_model.predict_proba(X_test); print("Successfully generated prediction probabilities.")
                    except (AttributeError, NotImplementedError): warnings.warn(f"Model '{cfg_model['type']}' does not support predict_proba, or 'probability=True' was not set. Skipping probability logging.")
                    except Exception as e: warnings.warn(f"An error occurred during predict_proba: {e}. Skipping probability logging.")
                
                y_pred_raw = final_model.predict(X_test)
                y_pred_final = np.clip(np.expm1(y_pred_raw), 0, None) if cfg_model['mode'] == 'regressor' and cfg_model['log_transform'] else y_pred_raw
                idx = 6
                maps_test = split_results[idx+1] if all_maps else None; idx += 2 if all_maps else 0
                masks_test = split_results[idx+1] if all_fft_masks else None
                y_final_eval, preds_final_eval, paths_final_eval, maps_final_eval, masks_final_eval = y_test, y_pred_final, paths_test, maps_test, masks_test
                X_pdp = X_train
        
        # --- 4. Final Reporting and Logging ---
        print("\n--- Final Evaluation Report ---")
        if cfg_model['mode'] == 'classifier':
            preds_final_eval_int = preds_final_eval.astype(int)
            report_str = classification_report(y_final_eval, preds_final_eval_int, target_names=encoder.classes_, zero_division=0)
            print(report_str)
            
            if cfg_wandb['use_wandb']:
                if pd:
                    # --- DEFINITIVE FIX START ---
                    # Create the report dictionary
                    report_dict = classification_report(y_final_eval, preds_final_eval_int, target_names=encoder.classes_, output_dict=True, zero_division=0)
                    
                    # Log accuracy separately
                    accuracy = report_dict.pop('accuracy', None)
                    if accuracy is not None:
                        wandb.log({'eval/accuracy': accuracy})
                        
                    # Prepare the DataFrame
                    report_df = pd.DataFrame(report_dict).transpose().reset_index().rename(columns={'index': 'class'})
                    
                    # Create a wandb.Table and manually add data row-by-row with coerced types
                    report_table = wandb.Table(columns=report_df.columns.tolist())
                    for index, row in report_df.iterrows():
                        # Explicitly cast all numeric types to native Python floats to ensure consistency.
                        # This is the key to preventing the W&B TypeError.
                        clean_row = [
                            row['class'], 
                            float(row['precision']), 
                            float(row['recall']), 
                            float(row['f1-score']), 
                            float(row['support'])
                        ]
                        report_table.add_data(*clean_row)
                        
                    # Log the manually created table
                    wandb.log({'eval/classification_report_table': report_table})
                    # --- DEFINITIVE FIX END ---
                
                plot_confusion_matrix_wandb(y_final_eval, preds_final_eval_int, encoder.classes_, use_wandb=True)
        else: # Regressor
            mse, r2 = mean_squared_error(y_final_eval, preds_final_eval), r2_score(y_final_eval, preds_final_eval)
            print(f"MSE: {mse:.4f}, R2: {r2:.4f}")
            if cfg_wandb['use_wandb']: wandb.log({"eval/mse": mse, "eval/r2": r2})
        
        if cfg_wandb['use_wandb']:
            if cfg_model['mode'] == 'regressor':
                log_interactive_scatter_with_images_wandb(y_final_eval, preds_final_eval, paths_final_eval, "Final Evaluation: True vs Pred", "True", "Pred", "eval/true_vs_pred_interactive", cfg_output['dir'], cfg_wandb['jpeg_quality'])
            
            if cfg_wandb['log_predictions_table']:
                table_name = "Eval Predictions"
                if cfg_model['grid_search']['enabled']: table_name = "GridSearch Test Set Predictions"
                elif cfg_model['cross_validation']['enabled']: table_name = "OOF Predictions"
                log_test_predictions_to_wandb(paths_final_eval, y_final_eval, preds_final_eval, temp_dir, cfg_model['mode'], table_name, encoder, maps_final_eval, fft_masks=masks_final_eval, y_probas=probas_final_eval, jpeg_quality=cfg_wandb['jpeg_quality'], crop_config=cfg_crop)
            
            plot_pdp_wandb(final_model, X_pdp, list(range(min(4, X_pdp.shape[1]))), use_wandb=True)
        
        if cfg_output['save_model']:
            model_path = os.path.join(cfg_output['dir'], "model.joblib")
            print(f"\nSaving final model to {model_path}...")
            dump(final_model, model_path)
            if cfg_wandb['use_wandb'] and cfg_wandb['log_model_artifact']:
                run_name = wandb.run.name or "run"
                artifact = wandb.Artifact(f"{run_name}-{cfg_model['type']}-model", type="model", metadata=config)
                artifact.add_file(model_path)
                wandb.log_artifact(artifact)
                print("Model artifact logged to W&B.")

    finally:
        if 'wandb' in locals() and wandb.run:
            wandb.finish()
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            print(f"Cleaned up temporary directory: {temp_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run SVM/XGB experiment from a YAML config file.")
    parser.add_argument('--config', type=str, required=True, help='Path to the YAML configuration file.')
    args = parser.parse_args()
    if not os.path.exists(args.config): raise FileNotFoundError(f"Config file not found at: {args.config}")
    config = load_config(args.config)
    main(config)