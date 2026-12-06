---
title: Nxgen Diagnostics
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
---

[README.md](https://github.com/user-attachments/files/35653020/README.md)
# Analyzing Brain Tumor MRI Scans with DINO and SA-TransUNet Pipeline



##### **Background**

&#x20;

According to Jefferey Hinton, hundreds of thousands of patients are misdiagnosed each year. While these numbers might seems staggering, some neural network models have already proven to be less error prone at humans in some diagnostic contexts when working with multiple agents, so developing technologies that further this end will eventually solve the need for more medical physicians. As an educational exercise, We aim to develop a pipeline that decides whether a patient has a brain tumor from T1 MRI scans, the type of brain tumor, and its corresponding segmentation masks. 

##### 

##### **Overview**



This project uses a vision transformer from the DINO family to extract features from the BRISC MRI dataset's images to classify them according to 4 classes (: (G) glioma, (M) meningioma, (P) pituitary tumor, or (N) no tumor) as done in \[1]. Using an SVM head leads to better results than the MLP. For tumor positive examples, we borrowed an SA-TransUNet model \[2] to create segmentation masks. A final hardcoded python script generates a report for each output showing the original MRI scans, the predicted tumor type, its corresponding mask, and suggested websites containing information about the tumor type, possible treatments, relevant information, and next steps.



##### **NEW Diagram Workflow**



![MRI Pipeline Diagram](pipeline_diagram.png)



## Running the Application in Google Colab

The application can be executed directly in Google Colab without configuring a local Python environment.

1. Open a new notebook. 
2. We recommend a GPU runtime.
3. Copy and execute the following code:

```python
!git clone https://github.com/potent-yoperator/Nxgen-MRI-Diagnostics.git

%cd /content/Nxgen-MRI-Diagnostics

%pip install -q -r requirements.txt

%env GRADIO_SHARE=True

!python app.py
```

The application automatically downloads the model checkpoints,
initializes the class objects of the pipeline, and launches Gradio GUI.

The output will have Gradio URL to access the app through your browser.

**Optional** You can provide a Gemini API key directly from the interface. 
This serves the dual role of having the LLM analyze the results and acting as 
a chatbot for further questions.

**Note:** The app can only be used so long as Colab
runtime is active. It is intended for research and educational
purposes, not clinical diagnosis.


##### **Google Drive** 



**NOTEs:** 
Access provided only to UW-Madison Google Workspace members through link. 

Some of the .ipynb file paths were hardcoded, so they might need to be revised


https://drive.google.com/drive/folders/10KGwKTI1Dsz_qcMMu-1BI5BsthOh6k35?usp=sharing



##### **References** 



\[1] https://doi.org/10.3390/electronics15050952

\[2] https://github.com/mohassan5286/Brain-Tumor-Segmentation-BRISC-2025

