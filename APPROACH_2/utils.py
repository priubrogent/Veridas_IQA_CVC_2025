
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torchvision.transforms.functional as F
from PIL import Image
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

def plot_confusion_matrix(cm, class_names, normalize=False, title='Confusion Matrix'):
    """
    Renders a confusion matrix using seaborn's heatmap.
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'

    fig, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    return fig

def plot_regression_results(y_true, y_pred, filenames=None, title='True vs. Predicted'):
    """
    Renders an interactive scatter plot for regression results with key metrics using Plotly.
    Shows filename on hover if provided.
    
    Args:
        y_true (list or np.ndarray): Array of true values.
        y_pred (list or np.ndarray): Array of predicted values.
        filenames (list or np.ndarray, optional): List of filenames for hover info.
        title (str): The title for the plot.
    """
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    errors = y_true - y_pred
    error_std = np.std(errors)

    data = {'True': y_true, 'Predicted': y_pred}
    if filenames is not None:
        data['filename'] = filenames
    
    df = pd.DataFrame(data)

    fig = px.scatter(
        df, x='True', y='Predicted', 
        hover_data=['filename'] if filenames is not None else None,
        title=title,
        width=800, height=800
    )

    # Add 'Perfect Prediction' line
    min_val = min(df['True'].min(), df['Predicted'].min()) - 0.5
    max_val = max(df['True'].max(), df['Predicted'].max()) + 0.5
    fig.add_shape(
        type='line',
        x0=min_val, y0=min_val,
        x1=max_val, y1=max_val,
        line=dict(color='red', dash='dash')
    )

    # Add stats text box
    stats_text = f"MAE: {mae:.3f}<br>MSE: {mse:.3f}<br>Error Std Dev: {error_std:.3f}"
    fig.add_annotation(
        x=0.05, y=0.95,
        xref="paper", yref="paper",
        text=stats_text,
        showarrow=False,
        font=dict(size=12, color="black"),
        align="left",
        bordercolor="black",
        borderwidth=1,
        bgcolor="wheat",
        opacity=0.8
    )

    fig.update_layout(
        xaxis_title="True Values",
        yaxis_title="Predicted Values",
        xaxis=dict(range=[min_val, max_val]),
        yaxis=dict(range=[min_val, max_val], scaleanchor="x", scaleratio=1)
    )

    return fig

def plot_prediction_distribution(y_true, y_pred, filenames=None, image_paths=None, title='Prediction Distribution', threshold=0.5):
    """
    Creates a "number line" plot showing the distribution of predictions.
    Points are plotted on a single horizontal axis, colored by error magnitude.
    A small amount of vertical jitter is added to prevent overlap.
    If `image_paths` are provided, they are added to the plot's custom data,
    allowing a calling script to implement click-to-open functionality.

    Args:
        y_true (list or np.ndarray): Array of true values.
        y_pred (list or np.ndarray): Array of predicted values.
        filenames (list or np.ndarray, optional): List of filenames for hover info.
        image_paths (list or np.ndarray, optional): List of full image paths corresponding
            to each prediction. Used for enabling click events in the final HTML.
        title (str): The title for the plot.
        threshold (float): The error threshold to color points green (good) vs. red (bad).
    """
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    errors = np.abs(y_pred - y_true)
    
    color_map = {'Correct (<= 0.5 error)': 'green', 'Incorrect (> 0.5 error)': 'red'}
    status = np.where(errors <= threshold, 'Correct (<= 0.5 error)', 'Incorrect (> 0.5 error)')

    data = {
        'Prediction': y_pred,
        'True Value': y_true,
        'Status': status,
        'Jitter': 0,
    }
    custom_data_cols = []
    hover_data_config = {
        'Jitter': False,
        'Prediction':':.3f', 
        'True Value': ':.3f',
    }
    
    if filenames is not None:
        data['filename'] = filenames
        hover_data_config['filename'] = True
        
    if image_paths is not None:
        data['image_path'] = image_paths
        custom_data_cols.append('image_path')

    df = pd.DataFrame(data)

    fig = px.scatter(
        df, x='Prediction', y='Jitter',
        color='Status',
        color_discrete_map=color_map,
        custom_data=custom_data_cols,
        hover_data=hover_data_config,
        title=title,
    )

    fig.update_layout(
        xaxis_title="Predicted Value",
        yaxis_title="",
        legend_title="Prediction Status",
        yaxis=dict(
            showticklabels=False,
            showgrid=False,
            zeroline=True,
            zerolinecolor='rgba(0,0,0,0.3)',
            zerolinewidth=2
        )
    )

    return fig


class CenterCropHalf:
    """A transform that center-crops an image to half its original size."""
    def __call__(self, img: Image.Image):
        w, h = img.size
        return F.center_crop(img, [h // 2, w // 2])