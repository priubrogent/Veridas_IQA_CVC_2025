import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_error_distribution(csv_filepath: str, bins: int = 50, save_plot: bool = True):
    """
    Reads a CSV file, calculates the prediction error (prediction - label),
    and plots a histogram of the error distribution.

    Args:
        csv_filepath (str): The path to the input CSV file.
                            The file must contain 'label' and 'prediction' columns.
        bins (int): The number of bins to use for the histogram.
        save_plot (bool): If True, saves the plot to a PNG file instead of showing it.
    """
    print(f"Processing '{csv_filepath}'...")
    try:
        df = pd.read_csv(csv_filepath)
        if 'label' not in df.columns or 'prediction' not in df.columns:
            print(f"  -> Skipping: CSV must contain 'label' and 'prediction' columns.")
            return
    except Exception as e:
        print(f"  -> Skipping: An error occurred while reading the file: {e}")
        return

    # Calculate the Error (Not Absolute)
    df['error'] = df['prediction'] - df['label']

    # Plot the Distribution
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 7))
    ax = sns.histplot(data=df, x='error', bins=bins, kde=True, color='royalblue')

    # Enhance the Plot
    mean_error = df['error'].mean()
    std_error = df['error'].std()

    plt.axvline(x=0, color='black', linestyle='-', linewidth=1.5, label='Zero Error (Perfect Prediction)')
    plt.axvline(x=mean_error, color='red', linestyle='--', linewidth=2, label=f'Mean Error: {mean_error:.4f}')

    # --- MODIFICATION 3: Add green threshold lines for correct predictions ---
    plt.axvline(x=0.5, color='green', linestyle='--', linewidth=1.5, label='Correct Prediction Threshold')
    plt.axvline(x=-0.5, color='green', linestyle='--', linewidth=1.5)


    # --- MODIFICATION 1: Smaller title font size ---
    plot_title = f'Prediction Error Distribution\n(File: {os.path.basename(csv_filepath)})'
    plt.title(plot_title, fontsize=14, weight='bold') # Changed from 16 to 14
    
    plt.xlabel('Error (Prediction - Label)', fontsize=12)
    plt.ylabel('Frequency (Count)', fontsize=12)
    plt.legend()

    stats_text = (f"Total Samples: {len(df)}\n"
                  f"Mean Error: {mean_error:.4f}\n"
                  f"Std Dev: {std_error:.4f}")
    plt.text(0.97, 0.97, stats_text, transform=ax.transAxes, fontsize=10,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5))
    
    plt.tight_layout()

    # Save or Show the Plot
    if save_plot:
        # --- MODIFICATION 2: Clean up output filename ---
        # Get the base name of the file without the extension
        base_filename = os.path.basename(csv_filepath)
        base_name_no_ext = os.path.splitext(base_filename)[0]

        # Define the prefix to remove
        prefix_to_remove = "distribution"
        
        # Remove the prefix if it exists
        if base_name_no_ext.startswith(prefix_to_remove):
            clean_base_name = base_name_no_ext[len(prefix_to_remove):]
            # Also remove any leading separators like '_' or '-'
            clean_base_name = clean_base_name.lstrip('_-')
        else:
            clean_base_name = base_name_no_ext
        
        # Create the new filename
        output_filename = f"{clean_base_name}_error_plot.png"
        
        plt.savefig(output_filename)
        print(f"  -> Plot saved to '{output_filename}'")
        plt.close()
    else:
        plt.show()

def process_all_distribution_csvs(directory: str = "."):
    """
    Finds and processes all CSV files in a given directory that start
    with 'distribution'.
    
    Args:
        directory (str): The directory to search for CSV files. Defaults to the
                         current directory.
    """
    files_processed = 0
    for filename in os.listdir(directory):
        if filename.startswith("distribution") and filename.endswith(".csv"):
            filepath = os.path.join(directory, filename)
            plot_error_distribution(filepath, save_plot=True)
            files_processed += 1
            
    if files_processed == 0:
        print("No CSV files starting with 'distribution' were found in the current folder.")
    else:
        print(f"\nFinished processing. A total of {files_processed} plots were generated.")


# --- Main Execution ---
if __name__ == "__main__":
    # --- Create dummy CSV files for demonstration ---
    print("--- Setting up demonstration files ---")
    csv_data_A = "filename,label,prediction\nfile1.jpg,4.0,4.1\nfile2.jpg,3.0,1.9\nfile3.jpg,2.5,2.4\nfile4.jpg,3.8,4.4\n"
    csv_data_B = "filename,label,prediction\nfileA.jpg,5.0,3.5\nfileB.jpg,5.0,3.8\nfileC.jpg,4.1,4.2\nfileD.jpg,4.9,5.5\n"
    
    with open("distribution_model_A_results.csv", "w") as f: f.write(csv_data_A)
    with open("distribution-model_B_results.csv", "w") as f: f.write(csv_data_B)
    with open("other_results.csv", "w") as f: f.write(csv_data_A)
    print("Dummy files created: 'distribution_model_A_results.csv', 'distribution-model_B_results.csv', 'other_results.csv'")
    print("-" * 35 + "\n")

    # --- Run the main processing function ---
    process_all_distribution_csvs()

    # --- Clean up demonstration files ---
    print("\n" + "-" * 35)
    print("--- Cleaning up demonstration files ---")
    # Remove CSVs
    os.remove("distribution_model_A_results.csv")
    os.remove("distribution-model_B_results.csv")
    os.remove("other_results.csv")
    # Remove generated PNGs
    if os.path.exists("model_A_results_error_plot.png"):
        os.remove("model_A_results_error_plot.png")
    if os.path.exists("model_B_results_error_plot.png"):
        os.remove("model_B_results_error_plot.png")
    print("Dummy files and generated plots removed.")