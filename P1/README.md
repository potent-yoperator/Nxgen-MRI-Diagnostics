**Source Attribution** Comments indicate papers, websites, and AI use attributions. 
Additionally, all the files have a safeguard for ensuring appropriate file importing 
which was AI generated. 

**Caution** These notebooks were intended to be run in a Google Colab environment 

P1: Brain Tumor MRI Analysis

BRISC_MRI_data_parsing.ipynb
- Purpose: Downloads and parses the BRISC 2025 dataset, saves classification and segmentation CSV files, and visualizes the data.
- **count_patterns**: Counts files matching specified patterns.
- **first_file**: Finds the first file matching a specified extension.

EfficientNetB3_MLP_Binary.ipynb
- Purpose: Trains and evaluates an EfficientNetB3 and MLP model for binary tumor classification.
- **walk_dir**: Prints the dataset directory structure.
- **download_shared_folder**: Downloads shared Google Drive files.
- **find_shared_files**: Locates required files in a directory.
- **resolve_shared_files**: Locates or downloads required files and checkpoints.

DINO_SVM_4classifier.ipynb
- Purpose: Extracts DINO embeddings and trains and evaluates an SVM for four-class tumor classification.
- **download_shared_folder**: Downloads shared Google Drive files.
- **find_shared_files**: Locates required files in a directory.
- **resolve_shared_files**: Locates or downloads required files and checkpoints.
- **rebase_image_path**: Updates image paths to the current dataset location.
- **DINO_feature_extraction**: Extracts the penultimate layer CLS embedding.

DINO_MLP_4classifier.ipynb
- Purpose: Trains and evaluates an MLP for four-class tumor classification using DINO embeddings.
- **download_shared_folder**: Downloads shared Google Drive files.
- **find_shared_files**: Locates required files in a directory.
- **resolve_shared_files**: Locates or downloads required files and checkpoints.
- **rebase_image_path**: Updates image paths to the current dataset location.

SA-TransUNet_segmentation.ipynb
- Purpose: Loads and evaluates the pretrained SA-TransUNet model for tumor segmentation.
- No custom functions.

LLM_Setup.ipynb
- Purpose: Tests Gemini API and local Qwen models for text generation.
- **gemini_generate**: Generates a Gemini response.
- **gemini_generate_stream**: Streams a Gemini response.
- **generate_response**: Generates a Qwen response.

app.ipynb
- Purpose: Integrates tumor classification, segmentation, and reporting in a Gradio interface.
- **process_uploaded_image**: Processes an uploaded MRI image.
- **chat**: Answers questions about the MRI analysis.
- **create_interface**: Builds the Gradio interface.

helpers.py
- Purpose: Provides shared dataset utilities.
- **walk_dir**: Prints the directory structure.
- **load_parsed_datasets**: Loads classification or segmentation CSV files from a specified directory.
