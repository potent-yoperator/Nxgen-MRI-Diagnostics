import pandas as pd
import os


# ==========================================
# CITATION / SOURCE ATTRIBUTION
# Original code retrieved from: https://www.kaggle.com/code/briscdataset/getting-started-with-brisc-2025
# Author: Amirreza Fateh, Yasin Rezvani, Sara Moayedi, Sadjad Rezvani, Fatemeh Fateh, Mansoor Fateh & Vahid Abolghasemi
# License: Apache 2.0 open source license.
# ==========================================
'''

'''
def walk_dir(base, max_depth=2):
    """
    Recursively walks through a directory and prints its structure up to a specified depth.

    Parameters:
    -----------
    base : str
        The root directory path to start walking from.
    max_depth : int, default=2
        The maximum depth level of subdirectories to display from the root.

    Returns:
    --------
    None
        Prints the directory structure directly to standard output.
    """
    for root, dirs, _ in os.walk(base):
        depth = root.replace(base, "").count(os.sep)
        if depth <= max_depth:
            indent = "  " * depth
            print(f"{indent}{os.path.basename(root)}/")
            for d in dirs:
                print(f"{indent}  {d}/")

# ==========================================
# CITATION / SOURCE ATTRIBUTION
# Helper Code generated/adapted with assistance from: Gemini (AI Assistant)
# Developer: Google
# License: Creative Commons Attribution 4.0 International
# Adaptation: Adapted I/O utility helpers
# =========================================
def load_parsed_datasets(checkpoint_dir, classification=True):
    """
    Loads the training and testing datasets from saved CSV files in Google Drive.

    Parameters:
    -----------
    checkpoint_dir : str
        The directory path in Google Drive where the parsed datasets are stored.
    classification : bool, default=True
        If True, loads classification CSVs. If False, loads segmentation CSVs.

    Returns:
    --------
    tuple of (pandas.DataFrame, pandas.DataFrame)
        A tuple containing (train_df, test_df).

    Raises:
    -------
    FileNotFoundError
        If the expected CSV files do not exist in the specified directory.
    """
    if classification:
        train_csv_path = os.path.join(checkpoint_dir, 'classification_train.csv')
        test_csv_path = os.path.join(checkpoint_dir, 'classification_test.csv')
        task_name = "classification"
    else:
        train_csv_path = os.path.join(checkpoint_dir, 'segmentation_train.csv')
        test_csv_path = os.path.join(checkpoint_dir, 'segmentation_test.csv')
        task_name = "segmentation"

    if os.path.exists(train_csv_path) and os.path.exists(test_csv_path):
        train_df = pd.read_csv(train_csv_path)
        test_df = pd.read_csv(test_csv_path)
        print(f"Successfully loaded {task_name} training dataset ({len(train_df)} samples) and testing dataset ({len(test_df)} samples) from Drive!")
        return train_df, test_df
    else:
        raise FileNotFoundError(f"Saved {task_name} CSV files were not found in {checkpoint_dir}. Please parse and save them first.")

# Example usage:
# train_cls_df, test_cls_df = load_parsed_datasets(checkpoint_dir, classification=True)
# train_seg_df, test_seg_df = load_parsed_datasets(checkpoint_dir, classification=False)