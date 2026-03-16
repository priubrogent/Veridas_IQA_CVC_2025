import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import json # Import json to parse the corners string

class MultiTaskCSVDataset(Dataset):
    """
    PyTorch Dataset for multi-task image quality assessment from a single CSV file.
    Supports both classification and regression outputs.

    Args:
        df (pd.DataFrame): The pandas DataFrame containing file names and labels.
        image_folder (str): The root directory where images are stored.
        label_maps (dict): A dictionary mapping task names to their label specifications.
        tasks (list): A list of task names to extract labels for.
        transform (callable, optional): A function/transform to apply to the images.
        output_type (str): 'classifier' or 'regressor'. Determines label dtype.
        use_corners_crop (bool): If True, filters for samples with 'corners' data and crops images.
    """
    def __init__(self, df: pd.DataFrame, image_folder: str, label_maps: dict, tasks: list, transform=None, output_type='classifier', use_corners_crop: bool = False):
        self.df = df.copy()
        self.image_folder = image_folder
        self.transform = transform
        self.tasks = tasks
        self.label_maps = label_maps
        self.output_type = output_type
        self.label_dtype = torch.float if self.output_type == 'regressor' else torch.long
        self.use_corners_crop = use_corners_crop

        if self.use_corners_crop:
            # Filter for rows where 'corners' is not null/empty
            self.df = self.df[self.df['corners'].notna() & (self.df['corners'] != '')].reset_index(drop=True)
            print(f"Filtered to {len(self.df)} samples with 'corners' data for cropping.")
        
        self.df = self.df.reset_index(drop=True) # Ensure index is clean after filtering

        for task in self.tasks:
            task_map = self.label_maps.get(task, {})
            self.df[f'label_{task}'] = self.df.apply(
                lambda row: self._get_label(row, task_map), axis=1
            )
        
        self.class_names = {}
        for task in self.tasks:
            task_map = self.label_maps[task]
            sorted_labels = sorted(task_map.items(), key=lambda item: item[1])
            self.class_names[task] = [name for name, val in sorted_labels]

    def _get_label(self, row, label_map):
        """Finds the integer label for a single task from a DataFrame row."""
        for col_name, label_value in label_map.items():
            if col_name in row and (row[col_name] is True or str(row[col_name]).upper() == 'TRUE'):
                return label_value
        return 0  # Return 0 if no label is found for this task (unlabeled sample)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_folder, row['filename'])
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            print(f"Warning: Image not found at {img_path}. Returning a dummy image.")
            image = Image.new('RGB', (224, 224), color='red')
            dummy_labels = {task: torch.tensor(0, dtype=self.label_dtype) for task in self.tasks}
            return image, dummy_labels # Return dict of dummy labels

        if self.use_corners_crop and 'corners' in row and pd.notna(row['corners']) and row['corners'] != '':
            try:
                corners_str = row['corners'].replace("'", "\"") # Replace single quotes with double for valid JSON
                corners_data = json.loads(corners_str)
                
                top_left = corners_data['topLeft']
                bottom_right = corners_data['bottomRight']

                # Calculate bounding box
                min_x = min(top_left[0], bottom_right[0])
                min_y = min(top_left[1], bottom_right[1])
                max_x = max(top_left[0], bottom_right[0])
                max_y = max(top_left[1], bottom_right[1])

                # Ensure coordinates are within image bounds
                img_w, img_h = image.size
                min_x = max(0, min_x)
                min_y = max(0, min_y)
                max_x = min(img_w, max_x)
                max_y = min(img_h, max_y)

                if min_x < max_x and min_y < max_y: # Ensure valid crop area
                    image = image.crop((min_x, min_y, max_x, max_y))
                else:
                    print(f"Warning: Invalid crop coordinates for {img_path}. Skipping crop.")

            except (json.JSONDecodeError, KeyError, IndexError) as e:
                print(f"Warning: Could not parse or use 'corners' data for {img_path}: {e}. Skipping crop.")


        if self.transform:
            image = self.transform(image)

        labels = {
            task: torch.tensor(row[f'label_{task}'], dtype=self.label_dtype)
            for task in self.tasks
        }

        return image, labels
    

class MultiTaskCSVDatasetInference(Dataset):
    """
    PyTorch Dataset for multi-task image quality assessment from a single CSV file.
    Supports both classification and regression outputs.

    Args:
        df (pd.DataFrame): The pandas DataFrame containing file names and labels.
        image_folder (str): The root directory where images are stored.
        label_maps (dict): A dictionary mapping task names to their label specifications.
        tasks (list): A list of task names to extract labels for.
        transform (callable, optional): A function/transform to apply to the images.
        output_type (str): 'classifier' or 'regressor'. Determines label dtype.
        use_corners_crop (bool): If True, filters for samples with 'corners' data and crops images.
    """
    def __init__(self, df: pd.DataFrame, image_folder: str, label_maps: dict, tasks: list, transform=None, output_type='classifier', use_corners_crop: bool = False):
        self.df = df.copy()
        self.image_folder = image_folder
        self.transform = transform
        self.tasks = tasks
        self.label_maps = label_maps
        self.output_type = output_type
        self.label_dtype = torch.float if self.output_type == 'regressor' else torch.long
        self.use_corners_crop = use_corners_crop

        # THIS BLOCK IS REMOVED. The DataFrame is now expected to be pre-filtered
        # by the get_dataloader function before being passed to this class.
        # if self.use_corners_crop:
        #     # Filter for rows where 'corners' is not null/empty
        #     self.df = self.df[self.df['corners'].notna() & (self.df['corners'] != '')].reset_index(drop=True)
        #     print(f"Filtered to {len(self.df)} samples with 'corners' data for cropping in inference.")
        
        self.df = self.df.reset_index(drop=True) # Ensure index is clean after filtering

        # Pre-proces labels for all tasks
        for task in self.tasks:
            task_map = self.label_maps.get(task, {})
            self.df[f'label_{task}'] = self.df.apply(
                lambda row: self._get_label(row, task_map), axis=1
            )
        
        self.class_names = {}
        for task in self.tasks:
            task_map = self.label_maps[task]
            sorted_labels = sorted(task_map.items(), key=lambda item: item[1])
            self.class_names[task] = [name for name, val in sorted_labels]

    def _get_label(self, row, label_map):
        """Finds the integer label for a single task from a DataFrame row."""
        for col_name, label_value in label_map.items():
            if col_name in row and (row[col_name] is True or str(row[col_name]).upper() == 'TRUE'):
                return label_value
        return 0  # Return 0 if no label is found for this task (unlabeled sample)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_folder, row['filename'])
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            print(f"Warning: Image not found at {img_path}. Returning a dummy image.")
            image = Image.new('RGB', (224, 224), color='red')
            dummy_labels = {task: torch.tensor(0, dtype=self.label_dtype) for task in self.tasks}
            return image, dummy_labels, row['filename'] # Return dict of dummy labels

        if self.use_corners_crop and 'corners' in row and pd.notna(row['corners']) and row['corners'] != '':
            try:
                corners_str = row['corners'].replace("'", "\"") # Replace single quotes with double for valid JSON
                corners_data = json.loads(corners_str)
                
                top_left = corners_data['topLeft']
                bottom_right = corners_data['bottomRight']

                # Calculate bounding box
                min_x = min(top_left[0], bottom_right[0])
                min_y = min(top_left[1], bottom_right[1])
                max_x = max(top_left[0], bottom_right[0])
                max_y = max(top_left[1], bottom_right[1])
                
                # Ensure coordinates are within image bounds
                img_w, img_h = image.size
                min_x = max(0, min_x)
                min_y = max(0, min_y)
                max_x = min(img_w, max_x)
                max_y = min(img_h, max_y)

                if min_x < max_x and min_y < max_y: # Ensure valid crop area
                    image = image.crop((min_x, min_y, max_x, max_y))
                else:
                    print(f"Warning: Invalid crop coordinates for {img_path}. Skipping crop.")

            except (json.JSONDecodeError, KeyError, IndexError) as e:
                print(f"Warning: Could not parse or use 'corners' data for {img_path}: {e}. Skipping crop.")

        if self.transform:
            image = self.transform(image)

        labels = {
            task: torch.tensor(row[f'label_{task}'], dtype=self.label_dtype)
            for task in self.tasks
        }

        return image, labels, row['filename']