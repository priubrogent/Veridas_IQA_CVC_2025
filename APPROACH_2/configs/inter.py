import os
import yaml
import argparse
import sys

def create_resized_configs(config_folder):
    """
    Iterates through a folder of YAML config files and creates copies
    with an input_size of 224.

    Args:
        config_folder (str): The path to the folder containing config files.
    """
    if not os.path.isdir(config_folder):
        print(f"Error: Folder not found at '{config_folder}'")
        sys.exit(1)

    print(f"Scanning for config files in: {config_folder}\n")
    
    # List to store the names of the files to process
    files_to_process = []
    for filename in os.listdir(config_folder):
        # We are looking for yaml files that are configured for size 512
        if filename.endswith(('.yaml', '.yml')) and 'size512' in filename:
            # Check if a size 224 version already exists
            new_filename = filename.replace('size512', 'size224')
            new_path = os.path.join(config_folder, new_filename)
            
            if os.path.exists(new_path):
                print(f"Skipping '{filename}' as its 'size224' counterpart already exists.")
                continue
            
            files_to_process.append(filename)

    if not files_to_process:
        print("No original config files with 'size512' found to process.")
        return

    print(f"Found {len(files_to_process)} config file(s) to process.\n")

    for filename in files_to_process:
        original_path = os.path.join(config_folder, filename)
        
        try:
            with open(original_path, 'r') as f:
                config_data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            print(f"Warning: Could not parse {filename}. Error: {e}. Skipping.")
            continue
        except Exception as e:
            print(f"Warning: An unexpected error occurred while reading {filename}. Error: {e}. Skipping.")
            continue
        
        print(f"Processing: {filename}")
        
        # --- Configuration Changes ---
        
        # 1. Change the model input size to 224
        # Use .get() for safe access to avoid errors if keys don't exist
        model_section = config_data.get('model', {})
        if 'input_size' in model_section:
            model_section['input_size'] = 224
            print("  - Set model.input_size to 224")
        else:
            print(f"  - Warning: 'model.input_size' key not found in {filename}. Not changed.")

        # 2. (Optional but recommended) Update project and run names for clarity
        if 'project_name' in config_data and isinstance(config_data['project_name'], str):
            config_data['project_name'] = config_data['project_name'].replace('512', '224')
            print(f"  - Updated project_name to '{config_data['project_name']}'")

        if 'run_name_base' in config_data and isinstance(config_data['run_name_base'], str):
            config_data['run_name_base'] = config_data['run_name_base'].replace('size512', 'size224')
            print(f"  - Updated run_name_base to '{config_data['run_name_base']}'")

        # --- File Creation ---

        # Create the new filename and path
        new_filename = filename.replace('size512', 'size224')
        new_path = os.path.join(config_folder, new_filename)
        
        # Save the new configuration file
        try:
            with open(new_path, 'w') as f:
                # Use sort_keys=False to maintain the original order of keys
                yaml.dump(config_data, f, default_flow_style=False, sort_keys=False)
            print(f"  -> Created new config: {new_filename}")
        except Exception as e:
             print(f"  -> Error creating file {new_filename}. Error: {e}")

        print("-" * 20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Generate copies of YAML config files with input_size set to 224.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        'config_folder',
        type=str,
        help='Path to the folder containing your YAML configuration files.'
    )
    
    args = parser.parse_args()
    create_resized_configs(args.config_folder)
    print("\nDone.")