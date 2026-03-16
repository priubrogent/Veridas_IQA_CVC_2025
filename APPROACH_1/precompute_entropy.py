"""
SVR/SVM Visualizations & Positive-Domain Handling with YAML Configuration

This script is now driven by a YAML configuration file for better experiment management.
All settings for data, features, model, and logging are defined in a single file.

NEW FEATURE: Advanced CSV-based Dataset Filtering
- The config `data.dataset_info` can point to a metadata CSV.
- The config `data.origin` can be used to filter images from the CSV with special rules:
  - 'original': Use only images marked as 'original'.
  - 'augmentation': Use all images marked 'augmentation' PLUS all 'no_blurriness' images.
  - null: Use all images found on disk (disables filtering).

NEW FEATURE: Consistent Downsampling for FFT
- A new config `features.downsample_for_fft` is added (e.g., 4).
- The image is now downsampled by this factor *before* the FFT is computed.
- This ensures the FFT mask is generated from an image of the same resolution
  as the one used for the pre-cached entropy maps, eliminating resolution mismatches.
- The cache path for FFTs is now specific to the downsample factor.

Requires `PyYAML` and `pandas`.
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

from sklearn.model_selection import train_test_split, learning_curve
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
        'data': {
            'image_dir': './data',
            'categories': ['class1', 'class2'],
            'cache_dir': './.cache',
            'config': 'default_config',
            'dataset_info': None,
            'origin': None
        },
        'features': {
            'descriptor': 'entropy',
            'bins': 100,
            'canny_th1': 20,
            'canny_th2': 80,
            'fft_mask': False,
            'fft_cache_dir': os.path.join('.cache', 'fft_cache'),
            'downsample_for_fft': 1  # Downsample factor for consistency
        },
        'model': {'type': 'svm', 'mode': 'regressor', 'log_transform': False, 'test_size': 0.3, 'random_state': 42},
        'output': {'dir': 'plots', 'export_plots': False, 'export_excel': False, 'excel_path': 'train_predictions.xlsx'},
        'wandb': {'use_wandb': False, 'project': 'svm-diagnostics', 'entity': None, 'run_name': None, 'jpeg_quality': 85},

    }
    with open(config_path, 'r') as f:
        user_config = yaml.safe_load(f)
    return update_dict_recursively(default_config, user_config)

# --- FFT Caching and Masking Functions ---

def get_or_compute_fft(image_path, cache_dir, downsample=1):
    """
    Loads a cached FFT or computes it after downsampling.
    The cache path now depends on the downsample factor.
    """
    path_parts = image_path.split(os.sep)
    try:
        # Create a relative path from the main data directory to preserve folder structure in cache
        data_index = path_parts.index(os.path.basename(os.path.normpath(cfg_data['image_dir'])))
        relative_path = os.path.join(*path_parts[data_index + 1:])
    except ValueError:
        # Fallback if the data_dir is not in the path (e.g., for absolute paths)
        relative_path = os.path.join(path_parts[-2], path_parts[-1])

    # Cache filename is now specific to the downsample factor
    cache_path = os.path.join(cache_dir, f"{relative_path}.ds{downsample}.fft.npy")

    if os.path.exists(cache_path):
        return np.load(cache_path)
    else:
        # print(f"Computing and caching FFT for {os.path.basename(image_path)} with downsample={downsample}")
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found at {image_path}")

        # Downsample the image before FFT, mirroring the entropy script
        if downsample > 1:
            h, w = img.shape
            new_w, new_h = w // downsample, h // downsample
            if new_w > 0 and new_h > 0:
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                warnings.warn(f"Downsample factor {downsample} too large for {image_path}. Using original size.")

        f = np.fft.fft2(img)
        fshift = np.fft.fftshift(f)

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, fshift)
        return fshift

def generate_mask_from_fft(fshift, r_low=30):
    """Generates a high-pass frequency mask from a pre-computed FFT."""
    rows, cols = fshift.shape
    crow, ccol = rows // 2, cols // 2

    y, x = np.ogrid[:rows, :cols]
    distance = np.sqrt((y - crow)**2 + (x - ccol)**2)
    mask = np.zeros((rows, cols), np.uint8)
    mask[distance > r_low] = 1

    fshift_filtered = fshift * mask
    f_ishift = np.fft.ifftshift(fshift_filtered)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)

    final_mask = ((img_back / img_back.max()) > 0.5).astype('float')
    return final_mask

# --- Helper Functions (Data, Plotting, Export) ---
def load_entropy_maps(cache_dir, config_name, image_paths, labels_from_images):
    """Loads entropy maps without cropping."""
    base_path = os.path.join(cache_dir, config_name)
    maps, labels_out, final_image_paths = [], [], []
    image_path_by_cat = {}
    for path, label in zip(image_paths, labels_from_images):
        if label not in image_path_by_cat: image_path_by_cat[label] = []
        image_path_by_cat[label].append(path)
    for cat in sorted(image_path_by_cat.keys()):
        cat_cache_dir = os.path.join(base_path, cat)
        if not os.path.isdir(cat_cache_dir):
            warnings.warn(f"Category cache directory not found: {cat_cache_dir}. Skipping.")
            continue
        for img_path in sorted(image_path_by_cat[cat]):
            npy_fp = os.path.join(cat_cache_dir, os.path.basename(img_path) + '.npy')
            if not os.path.exists(npy_fp):
                warnings.warn(f"Expected map not found for '{img_path}'. Skipping.")
                continue
            try:
                emap = np.load(npy_fp)
                maps.append(emap); labels_out.append(cat); final_image_paths.append(img_path)
            except Exception as e:
                warnings.warn(f"Could not load map '{npy_fp}': {e}. Skipping.")
    if not maps: raise FileNotFoundError(f"No maps found under {base_path}.")
    return maps, labels_out, final_image_paths

def maps_to_features(maps, num_bins):
    all_vals = np.concatenate([m.flatten() for m in maps])
    bin_edges = np.linspace(all_vals.min(), all_vals.max(), num_bins + 1)
    X = np.zeros((len(maps), num_bins), dtype=float)
    for idx, emap in enumerate(maps):
        hist, _ = np.histogram(emap.flatten(), bins=bin_edges, density=True)
        X[idx] = hist
    return X

def load_image_paths(root_dir, categories):
    image_paths, labels = [], []
    for cat in categories:
        cat_dir = os.path.join(root_dir, cat)
        if not os.path.isdir(cat_dir):
            warnings.warn(f"Image category dir not found: {cat_dir}. Skipping.")
            continue
        for fname in sorted(os.listdir(cat_dir)):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                image_paths.append(os.path.join(cat_dir, fname)); labels.append(cat)
    if not image_paths: raise FileNotFoundError(f"No images found under {root_dir} for {categories}")
    return image_paths, labels

def log_test_predictions_to_wandb(image_paths, y_true, y_pred, temp_dir, mode, encoder=None, entropy_maps=None, fft_masks=None, jpeg_quality=85):
    if wandb is None or wandb.run is None: return
    table_name = "test_predictions"; print(f"Logging predictions to wandb Table: {table_name}")

    columns = ["Image Thumbnail", "Filename", "True", "Predicted"]
    if fft_masks is not None: columns.insert(1, "FFT Mask")
    if entropy_maps is not None: columns.insert(1, "Entropy Map")

    table = wandb.Table(columns=columns)
    true_labels, pred_labels = (encoder.inverse_transform(y_true), encoder.inverse_transform(y_pred.astype(int))) if mode == 'classifier' and encoder else (y_true, y_pred)
    for i, (img_path, y_t, y_p) in enumerate(zip(image_paths, true_labels, pred_labels)):
        img = cv2.imread(img_path)
        wandb_img = "Image not found"
        if img is not None:
            h, w, _ = img.shape
            resized_img = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            temp_img_path = os.path.join(temp_dir, f"test_{i}.jpg")
            cv2.imwrite(temp_img_path, resized_img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            wandb_img = wandb.Image(temp_img_path)

        row_data = [wandb_img, os.path.basename(img_path), y_t, y_p]

        if fft_masks is not None:
            fft_mask_viz = (fft_masks[i] * 255).astype(np.uint8)
            row_data.insert(1, wandb.Image(fft_mask_viz))
        if entropy_maps is not None:
            emap_norm = cv2.normalize(entropy_maps[i], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            row_data.insert(1, wandb.Image(emap_norm))

        table.add_data(*row_data)
    wandb.log({table_name: table})

def log_interactive_scatter_with_images_wandb(x_data, y_data, image_paths, title, x_name, y_name, wandb_key, output_dir, jpeg_quality=85):
    if go is None: return warnings.warn("Plotly not installed. Skipping interactive scatter.")
    if wandb is None or wandb.run is None: return
    print(f"Generating interactive scatter plot: {title}")
    custom_data_for_hover = []
    for path in image_paths:
        try:
            img = cv2.imread(path)
            img_resized = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
            _, buffer = cv2.imencode('.jpg', img_resized, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            b64_img = base64.b64encode(buffer).decode('utf-8')
            filename = os.path.basename(path)
            custom_data_for_hover.append([f"data:image/jpeg;base64,{b64_img}", filename])
        except Exception: custom_data_for_hover.append([None, os.path.basename(path)])
    fig = go.Figure(data=go.Scatter(x=x_data, y=y_data, mode='markers', marker=dict(size=8, opacity=0.7), customdata=np.array(custom_data_for_hover), hovertemplate=(f"<b>Filename:</b> %{{customdata[1]}}<br><b>{x_name}:</b> %{{x:.2f}}<br><b>{y_name}:</b> %{{y:.2f}}<br><img src='%{{customdata[0]}}' width='96'><extra></extra>")))
    min_val, max_val = min(min(x_data), min(y_data)), max(max(x_data), max(y_data))
    fig.add_shape(type='line', x0=min_val, y0=min_val, x1=max_val, y1=max_val, line=dict(color='red', dash='dash'))
    fig.update_layout(title=title, xaxis_title=x_name, yaxis_title=y_name)
    html_path = os.path.join(output_dir, f"{wandb_key.replace('/', '_')}.html")
    fig.write_html(html_path, include_plotlyjs='cdn', full_html=False); wandb.log({wandb_key: wandb.Html(open(html_path))})

def log_scatter_wandb(x_data, y_data, x_name, y_name, title, wandb_key):
    if wandb is None or wandb.run is None or pd is None: return
    table = wandb.Table(dataframe=pd.DataFrame({"x": x_data, "y": y_data}))
    wandb.log({wandb_key: wandb.plot.scatter(table, x="x", y="y", title=title)})

def log_histogram_wandb(data, col_name, title, wandb_key):
    if wandb is None or wandb.run is None or pd is None: return
    table = wandb.Table(dataframe=pd.DataFrame({col_name: data}))
    wandb.log({wandb_key: wandb.plot.histogram(table, value=col_name, title=title)})

def log_qq_plot_wandb(residuals, wandb_key):
    if wandb is None or wandb.run is None or pd is None: return
    (osm, osr), _ = stats.probplot(residuals, dist="norm")
    table = wandb.Table(dataframe=pd.DataFrame({"theoretical_quantiles": osm, "sample_quantiles": osr}))
    wandb.log({wandb_key: wandb.plot.scatter(table, "theoretical_quantiles", "sample_quantiles", title="QQ Plot of Residuals")})

def log_learning_curve_wandb(clf, X_train, y_train, wandb_key):
    if wandb is None or wandb.run is None or pd is None: return
    train_sizes, train_scores, val_scores = learning_curve(clf, X_train, y_train, cv=5, scoring='neg_mean_squared_error', n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5))
    train_mse, val_mse = -train_scores.mean(axis=1), -val_scores.mean(axis=1)
    wandb.log({wandb_key: wandb.plot.line_series(xs=train_sizes, ys=[train_mse, val_mse], keys=["Training MSE", "Validation MSE"], title="Learning Curve", xname="Training Set Size")})

def plot_pdp_wandb(clf, X_train, features, use_wandb=False):
    if not use_wandb: return
    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        PartialDependenceDisplay.from_estimator(clf, X_train, features, ax=ax)
        plt.tight_layout(); wandb.log({"diagnostics/partial_dependence_plot": wandb.Image(plt)})
    except Exception as e: warnings.warn(f"Could not generate PDP plot: {e}")
    finally: plt.close()

def export_train_predictions_to_excel(train_paths, y_train_true, y_train_pred, output_path, mode, encoder=None):
    if pd is None: return print("Pandas required for Excel export.")
    try: import xlsxwriter
    except ImportError: return print("XlsxWriter required for Excel export.")
    print(f"Exporting training predictions to {output_path}...")
    correct_labels, predicted_labels = (encoder.inverse_transform(y_train_true), encoder.inverse_transform(y_train_pred.astype(int))) if mode == 'classifier' and encoder else (y_train_true, y_train_pred)
    df = pd.DataFrame({'Full Image Path': [os.path.abspath(p) for p in train_paths], 'Filename': [os.path.basename(p) for p in train_paths], 'Correct': correct_labels, 'Predicted': predicted_labels})
    with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
        df.to_excel(writer, sheet_name='Train Predictions', index=False)
        worksheet = writer.sheets['Train Predictions']
        for row_num, file_path in enumerate(df['Full Image Path'], 1):
            worksheet.write_url(row_num, df.columns.get_loc('Filename'), f"file:///{file_path.replace(os.sep, '/')}", string=os.path.basename(file_path))


def main(config):
    # Make config globally accessible for the new helper function
    global cfg_data
    cfg_wandb, cfg_data, cfg_features, cfg_model, cfg_output = config['wandb'], config['data'], config['features'], config['model'], config['output']

    temp_dir = os.path.join(cfg_output['dir'], "temp_wandb_images")
    if cfg_wandb['use_wandb']:
        os.makedirs(temp_dir, exist_ok=True)
        if wandb is None: raise ImportError("Wandb not installed.")
        wandb.init(project=cfg_wandb['project'], entity=cfg_wandb['entity'], name=cfg_wandb['run_name'], config=config)

    try:
        # --- Data Loading and Filtering ---
        all_image_paths_on_disk, all_labels_on_disk = load_image_paths(cfg_data['image_dir'], cfg_data['categories'])

        origin_filter = cfg_data.get('origin')
        if cfg_data.get('dataset_info') and origin_filter:
            if pd is None: raise ImportError("Pandas is required for CSV-based dataset filtering.")
            try: df_info = pd.read_csv(cfg_data['dataset_info'])
            except FileNotFoundError: raise FileNotFoundError(f"Metadata CSV not found: {cfg_data['dataset_info']}")

            if origin_filter == 'original':
                print(f"Filtering dataset by origin='original' using CSV '{cfg_data['dataset_info']}'")
                df_filtered = df_info[df_info['origin'] == 'original']
                allowed_filenames = set(df_filtered['filename'])
            elif origin_filter == 'augmentation':
                print(f"Applying custom filter: all 'augmentation' images PLUS all 'no_blurriness' images.")
                df_augmented = df_info[df_info['origin'] == 'augmentation']
                augmented_filenames = set(df_augmented['filename'])
                if 'no_blurriness' not in df_info.columns: raise ValueError("'no_blurriness' column not found in metadata CSV.")
                df_no_blur = df_info[df_info['no_blurriness'] == True]
                no_blur_filenames = set(df_no_blur['filename'])
                allowed_filenames = augmented_filenames.union(no_blur_filenames)
            else:
                raise ValueError(f"Unsupported 'data.origin': '{origin_filter}'. Use 'original', 'augmentation', or null.")

            all_image_paths, all_labels = [], []
            for path, label in zip(all_image_paths_on_disk, all_labels_on_disk):
                if os.path.basename(path) in allowed_filenames:
                    all_image_paths.append(path); all_labels.append(label)
            if not all_image_paths: raise FileNotFoundError(f"No images found for filter origin='{origin_filter}'.")
            print(f"Filtered down to {len(all_image_paths)} images.")
        else:
            print("No origin filter specified. Using all images found on disk.")
            all_image_paths, all_labels = all_image_paths_on_disk, all_labels_on_disk

        # --- Feature Extraction and Optional Masking ---
        maps_for_split, generated_fft_masks = None, None

        if cfg_features['descriptor'] == 'entropy':
            maps, labels_list, source_paths = load_entropy_maps(cfg_data['cache_dir'], cfg_data['config'], all_image_paths, all_labels)

            if cfg_features['fft_mask']:
                print(f"Applying FFT mask (downsample factor: {cfg_features['downsample_for_fft']})...")
                masked_maps, generated_fft_masks = [], []
                fft_cache_dir = cfg_features['fft_cache_dir']
                os.makedirs(fft_cache_dir, exist_ok=True)

                for emap, path in zip(maps, source_paths):
                    try:
                        # Get/compute the FFT for the (potentially) downsampled image
                        fshift = get_or_compute_fft(
                            path,
                            fft_cache_dir,
                            cfg_features['downsample_for_fft']
                        )
                        mask_from_image = generate_mask_from_fft(fshift)

                        # This check remains as a safety net for misconfigured runs
                        if mask_from_image.shape != emap.shape:
                            warnings.warn(f"Shape mismatch for {os.path.basename(path)}: emap={emap.shape}, downsampled_mask={mask_from_image.shape}. Resizing mask to match emap.")
                            final_mask = cv2.resize(mask_from_image.astype(float), (emap.shape[1], emap.shape[0]), interpolation=cv2.INTER_NEAREST)
                        else:
                            final_mask = mask_from_image

                        masked_maps.append(emap * final_mask)
                        generated_fft_masks.append(final_mask)

                    except Exception as e:
                        warnings.warn(f"Could not apply FFT mask for {os.path.basename(path)}: {e}. Using original unmasked map.")
                        masked_maps.append(emap)
                        generated_fft_masks.append(np.zeros_like(emap, dtype=np.uint8))

                maps = masked_maps # Overwrite with masked maps for feature extraction

            X, y, maps_for_split = maps_to_features(maps, cfg_features['bins']), np.array(labels_list), maps
        else:
            raise NotImplementedError(f"Descriptor '{cfg_features['descriptor']}' is not implemented.")

        # --- Model Training and Evaluation ---
        encoder = None
        if cfg_model['mode'] == 'classifier':
            encoder = LabelEncoder()
            y = encoder.fit_transform(y)
        else:
            try:
                y = y.astype(float)
            except ValueError:
                mapping = {c: i for i, c in enumerate(cfg_data['categories'])}
                y = np.array([mapping[v] for v in y], dtype=float)
                print(f"Mapped categories to numeric: {mapping}")

        arrays_to_split = [X, y, source_paths]
        if maps_for_split: arrays_to_split.append(maps_for_split)
        if generated_fft_masks: arrays_to_split.append(generated_fft_masks)

        split_results = train_test_split(*arrays_to_split, test_size=cfg_model['test_size'], stratify=(y if cfg_model['mode']=='classifier' else None), random_state=cfg_model['random_state'])

        X_train, X_test, y_train, y_test, paths_train, paths_test = split_results[0:6]
        maps_train, maps_test, fft_masks_train, fft_masks_test = None, None, None, None
        current_idx = 6
        if maps_for_split:
            maps_train, maps_test = split_results[current_idx], split_results[current_idx + 1]
            current_idx += 2
        if generated_fft_masks:
            fft_masks_train, fft_masks_test = split_results[current_idx], split_results[current_idx + 1]

        y_train_transformed = np.log1p(y_train) if cfg_model['mode'] == 'regressor' and cfg_model['log_transform'] else y_train
        clf = (SVC(kernel='poly', degree=2, random_state=cfg_model['random_state'], probability=True) if cfg_model['type']=='svm' else XGBClassifier(random_state=cfg_model['random_state'], use_label_encoder=False, eval_metric='mlogloss')) if cfg_model['mode'] == 'classifier' else (SVR(kernel='poly', degree=2) if cfg_model['type']=='svm' else XGBRegressor(random_state=cfg_model['random_state']))
        clf.fit(X_train, y_train_transformed)
        y_pred, y_pred_train = clf.predict(X_test), clf.predict(X_train)

        if cfg_model['mode'] == 'regressor':
            if cfg_model['log_transform']:
                y_pred, y_pred_train = np.expm1(y_pred), np.expm1(y_pred_train)
            else:
                y_pred, y_pred_train = np.clip(y_pred, 0, None), np.clip(y_pred_train, 0, None)

        if cfg_output['export_plots'] or cfg_wandb['use_wandb']:
            os.makedirs(cfg_output['dir'], exist_ok=True)

        if cfg_model['mode'] == 'classifier':
            acc = accuracy_score(y_test, y_pred)
            report_dict = classification_report(encoder.inverse_transform(y_test), encoder.inverse_transform(y_pred.astype(int)), output_dict=True, zero_division=0)
            print(f"\n--- Test Set Results ---\nAccuracy: {acc:.4f}\n{classification_report(encoder.inverse_transform(y_test), encoder.inverse_transform(y_pred.astype(int)), zero_division=0)}")
            if cfg_wandb['use_wandb']:
                wandb.log({"test/accuracy": acc, "test/classification_report": wandb.Table(dataframe=pd.DataFrame(report_dict).transpose())})
                cm = confusion_matrix(encoder.inverse_transform(y_test), encoder.inverse_transform(y_pred.astype(int)), labels=encoder.classes_, normalize="pred")
                disp = ConfusionMatrixDisplay(cm, display_labels=encoder.classes_)
                disp.plot(ax=plt.gca())
                plt.title('Confusion Matrix (Test)')
                wandb.log({"test/confusion_matrix": wandb.Image(plt)})
                plt.close()
        else: # Regressor Mode
            mse_test, r2_test = mean_squared_error(y_test, y_pred), r2_score(y_test, y_pred)
            mse_train, r2_train = mean_squared_error(y_train, y_pred_train), r2_score(y_train, y_pred_train)
            print(f"\n--- Test Set Results ---\nMSE: {mse_test:.4f}\nR2: {r2_test:.4f}\n--- Train Set Results ---\nMSE: {mse_train:.4f}\nR2: {r2_train:.4f}")
            if cfg_wandb['use_wandb']:
                wandb.log({"test/mse": mse_test, "test/r2": r2_test, "train/mse": mse_train, "train/r2": r2_train})
                print("\nLogging Test Set Plots to W&B...")
                log_interactive_scatter_with_images_wandb(y_test, y_pred, paths_test, "True vs Predicted (Test)", "True", "Pred", "test/true_vs_pred_with_images", cfg_output['dir'], cfg_wandb['jpeg_quality'])
                res_test = y_test - y_pred
                log_histogram_wandb(res_test, "Residuals", "Residuals Histogram (Test)", "diagnostics/test_residuals_histogram_interactive")
                log_scatter_wandb(y_pred, res_test, "Predicted", "Residuals", "Residuals vs Predicted (Test)", "diagnostics/test_res_vs_pred_interactive")
                log_qq_plot_wandb(res_test, "diagnostics/test_qq_plot_interactive")
                print("Logging Train Set Plots to W&B...")
                log_scatter_wandb(y_train, y_pred_train, "True", "Pred", "True vs Predicted (Train)", "train/true_vs_pred_interactive")
                print("Logging General Diagnostic Plots to W&B...")
                log_learning_curve_wandb(clf, X_train, y_train_transformed, "diagnostics/learning_curve_interactive")
                plot_pdp_wandb(clf, X_train, list(range(min(4, X_train.shape[1]))), use_wandb=True)

        if cfg_wandb['use_wandb']:
            log_test_predictions_to_wandb(paths_test, y_test, y_pred, temp_dir, cfg_model['mode'], encoder, maps_test, fft_masks=fft_masks_test, jpeg_quality=cfg_wandb['jpeg_quality'])
        if cfg_output['export_excel']:
            export_train_predictions_to_excel(paths_train, y_train, y_pred_train, cfg_output['excel_path'], cfg_model['mode'], encoder)
        if cfg_wandb['use_wandb']:
            print("Logging model as a wandb artifact...")
            model_path = os.path.join(cfg_output['dir'], "model.joblib")
            dump(clf, model_path)
            artifact = wandb.Artifact(f"{cfg_model['type']}-{cfg_features['descriptor']}-model", "model", description=f"Trained {cfg_model['type']} {cfg_model['mode']} model.", metadata=config)
            artifact.add_file(model_path)
            wandb.log_artifact(artifact)
            print("Model artifact logged successfully.")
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
    config = load_config(args.config)
    main(config)