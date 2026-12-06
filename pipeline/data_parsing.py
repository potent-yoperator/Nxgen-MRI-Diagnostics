import os
import glob
from pathlib import Path
import pandas as pd

def walk_dir(base, max_depth=2):
    for root, dirs, _ in os.walk(base):
        depth = root.replace(base, "").count(os.sep)
        if depth <= max_depth:
            indent = "  " * depth
            print(f"{indent}{os.path.basename(root)}/")
            for d in dirs:
                print(f"{indent}  {d}/")

# ==========================================
# CITATION / SOURCE ATTRIBUTION
# Original code retrieved from: https://www.kaggle.com/code/briscdataset/getting-started-with-brisc-2025
# Author: Amirreza Fateh, Yasin Rezvani, Sara Moayedi, Sadjad Rezvani, Fatemeh Fateh, Mansoor Fateh & Vahid Abolghasemi
# License: Apache 2.0 open source license.
# Adapted with Gemini (AI Assistant) for easier rendering
# ==========================================


###############################################
# Plot distributions to see how balanced it is
###############################################

# In[4] — Distribution Plots
def count_patterns(patterns):
    return sum(len(glob.glob(p)) for p in patterns)


# In[7] — Histograms

# ==========================================
# CITATION / SOURCE ATTRIBUTION
# Original code retrieved from: https://www.kaggle.com/code/briscdataset/getting-started-with-brisc-2025
# Author: Amirreza Fateh, Yasin Rezvani, Sara Moayedi, Sadjad Rezvani, Fatemeh Fateh, Mansoor Fateh & Vahid Abolghasemi
# License: Apache 2.0 open source license.
# ==========================================

###############################################################
# Example of Glioma positive image / mask histogram comparison
###############################################################

def first_file(folder, exts):
    for ext in exts:
        fl = glob.glob(os.path.join(folder, f"*.{ext}"))
        if fl: return fl[0]
    return None


class BRISCData:
    def __init__(self, BASE_DIR):
        self.BASE_DIR = str(BASE_DIR)
        root = Path(BASE_DIR)
        self.classification_dir = root / "brisc2025" / "classification_task"
        if (root / "classification_task").is_dir():
            self.classification_dir = root / "classification_task"
            self.BASE_DIR = str(root.parent)

    walk_dir = staticmethod(walk_dir)
    count_patterns = staticmethod(count_patterns)
    first_file = staticmethod(first_file)

    def load_split(self, split):
        root = self.classification_dir / split
        paths = sorted(
            p for p in root.glob("*/*")
            if p.suffix.lower() in {".jpg", ".png", ".jpeg"}
        )
        if not paths:
            raise FileNotFoundError(f"No classification images found under {root}")

        return pd.DataFrame({
            "filepaths": paths,
            "labels": [p.parent.name for p in paths],
        })

    #creates the same two columns the rest of the code expects

    def parse_classification(self):
        BASE_DIR = self.BASE_DIR
        # ==========================================
        # CITATION / SOURCE ATTRIBUTION
        # Original code retrieved from:https://www.kaggle.com/code/abdallahwagih/brain-tumor-detection#Data-Preprocessing
        # Author: Abdallah Wagih Ibrahim
        # License: Apache 2.0 open source license.
        # Adapted: Altered code to fit BRISC tree structure with LLM help (Gemini)
        # ==========================================

        ###############################
        # TRAINING DATA
        ###############################

        # Define the base directory for classification train
        classification_train_dir = os.path.join(BASE_DIR, "brisc2025", "classification_task", "train")

        filepaths = []
        labels = []

        # Check if directory exists
        if os.path.exists(classification_train_dir):
            # Iterate through each class folder (glioma, pituitary, meningioma, no_tumor)
            classes = sorted(os.listdir(classification_train_dir))
            for class_name in classes:
                class_dir = os.path.join(classification_train_dir, class_name)
                if os.path.isdir(class_dir):
                    for file in os.listdir(class_dir):
                        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                            filepaths.append(os.path.join(class_dir, file))
                            labels.append(class_name)

        # Create classification dataframe
        classification_df = pd.DataFrame({
            'filepaths': filepaths,
            'labels': labels
        })

        print(f"Loaded {len(classification_df)} training images for Classification Task.")
        print("\nTraining Class distributions:\n", classification_df['labels'].value_counts())


        ###############################
        # TEST DATA
        ###############################
        # Define the base directory for classification test
        classification_test_dir = os.path.join(BASE_DIR, "brisc2025", "classification_task", "test")

        test_filepaths = []
        test_labels = []

        if os.path.exists(classification_test_dir):
            classes = sorted(os.listdir(classification_test_dir))
            for class_name in classes:
                class_dir = os.path.join(classification_test_dir, class_name)
                if os.path.isdir(class_dir):
                    for file in os.listdir(class_dir):
                        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                            test_filepaths.append(os.path.join(class_dir, file))
                            test_labels.append(class_name)

        # Create classification test dataframe
        classification_test_df = pd.DataFrame({
            'filepaths': test_filepaths,
            'labels': test_labels
        })

        print(f"Loaded {len(classification_test_df)} test images for Classification Task.")
        print("\nTest Class distributions:\n", classification_test_df['labels'].value_counts())
        return classification_df, classification_test_df

    def parse_segmentation(self):
        BASE_DIR = self.BASE_DIR
        # ==========================================
        # CITATION / SOURCE ATTRIBUTION
        # Original code retrieved from:https://www.kaggle.com/code/abdallahwagih/brain-tumor-detection#Data-Preprocessing
        # Author: Abdallah Wagih Ibrahim
        # License: Apache 2.0 open source license.
        # Adapted: Altered code to fit BRISC tree structure and segmentation task
        # with LLM help (Gemini)
        # ==========================================

        #####################################
        # TRAINING / EVAL DATASETS
        #####################################
        # Define the base directory for segmentation train
        segmentation_images_dir = os.path.join(BASE_DIR, "brisc2025", "segmentation_task", "train", "images")
        segmentation_masks_dir = os.path.join(BASE_DIR, "brisc2025", "segmentation_task", "train", "masks")

        image_paths = []
        mask_paths = []

        if os.path.exists(segmentation_images_dir):
            for file in sorted(os.listdir(segmentation_images_dir)):
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(segmentation_images_dir, file)

                    # Map corresponding mask filename (often same name or similar extension)
                    # We search for png or jpg matching mask files
                    mask_name = file.replace(".jpg", ".png").replace(".jpeg", ".png")
                    mask_path = os.path.join(segmentation_masks_dir, mask_name)

                    if os.path.exists(mask_path):
                        image_paths.append(img_path)
                        mask_paths.append(mask_path)

        segmentation_df = pd.DataFrame({
            'image_path': image_paths,
            'mask_path': mask_paths
        })

        print(f"Loaded {len(segmentation_df)} image-mask pairs for Segmentation Task.")

        #####################################
        # TESTING DATASET
        #####################################

        # Define the base directory for segmentation test
        segmentation_test_images_dir = os.path.join(BASE_DIR, "brisc2025", "segmentation_task", "test", "images")
        segmentation_test_masks_dir = os.path.join(BASE_DIR, "brisc2025", "segmentation_task", "test", "masks")

        test_image_paths = []
        test_mask_paths = []

        if os.path.exists(segmentation_test_images_dir):
            for file in sorted(os.listdir(segmentation_test_images_dir)):
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(segmentation_test_images_dir, file)

                    # Map corresponding mask filename (often same name with .png extension)
                    mask_name = file.replace(".jpg", ".png").replace(".jpeg", ".png")
                    mask_path = os.path.join(segmentation_test_masks_dir, mask_name)

                    if os.path.exists(mask_path):
                        test_image_paths.append(img_path)
                        test_mask_paths.append(mask_path)

        segmentation_test_df = pd.DataFrame({
            'image_path': test_image_paths,
            'mask_path': test_mask_paths
        })

        print(f"Loaded {len(segmentation_test_df)} test image-mask pairs for Segmentation Task.")
        return segmentation_df, segmentation_test_df

    def save_csv(self, checkpoint_dir):
        classification_df, classification_test_df = self.parse_classification()
        segmentation_df, segmentation_test_df = self.parse_segmentation()
        os.makedirs(checkpoint_dir, exist_ok=True)


        # Define output file paths in the Google Drive directory
        train_csv_path = os.path.join(checkpoint_dir, 'classification_train.csv')
        test_csv_path = os.path.join(checkpoint_dir, 'classification_test.csv')
        train_segmentation_csv_path = os.path.join(checkpoint_dir, 'segmentation_train.csv')
        test_segmentation_csv_path = os.path.join(checkpoint_dir, 'segmentation_test.csv')

        # Save DataFrames to CSV
        classification_df.to_csv(train_csv_path, index=False)
        classification_test_df.to_csv(test_csv_path, index=False)
        segmentation_df.to_csv(train_segmentation_csv_path, index=False)
        segmentation_test_df.to_csv(test_segmentation_csv_path, index=False)


        print(f"Saved classification training dataset to: {train_csv_path}")
        print(f"Saved classification test dataset to: {test_csv_path}")
        print(f"Saved segmentation training dataset to: {train_segmentation_csv_path}")
        print(f"Saved segmentation test dataset to: {test_segmentation_csv_path}")
