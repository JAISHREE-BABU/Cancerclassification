# Automated Cancer Tissue Classification System

This repository contains a complete deep learning solution for classifying histopathological images of cancer tissues using the **PathMNIST** dataset (part of the MedMNIST benchmark). The aim is to accurately and efficiently map histopathology images into their respective cancer tissue types.

## Features Included
1. **End-to-End Training Script (`train.py`)**: 
   - Uses PyTorch to implement a Custom Convolutional Neural Network (CNN).
   - Preprocesses data through normalizations and augmentation (Random Flips, Rotations) for better generalization.
   - Splits PathMNIST data automatically into Train, Validation, and Test datasets.
   - Outputs visualizations including training/validation loss, accuracy graphs (`training_curves.png`), and a confusion matrix (`confusion_matrix.png`).
   - Produces evaluation metrics on the test set: Accuracy, Precision, Recall, and F1-score (`model_results.json`).
   - Saves the final model parameters to `pathmnist_simplecnn.pth`.

2. **Web Application (`app.py`)**:
   - A minimalist, simple-to-use user interface using `Streamlit`.
   - Allows users to upload histopathology images and receive an immediate classification and confidence score.

## Dataset Info (PathMNIST)
The dataset consists of 9 classes of tissue types indicating different colon tissue regions:
- `0`: Adipose (ADI)
- `1`: Background (BACK)
- `2`: Debris (DEB)
- `3`: Lymphocytes (LYM)
- `4`: Mucus (MUC)
- `5`: Smooth Muscle (MUS)
- `6`: Normal Colon Mucosa (NORM)
- `7`: Cancer-Associated Stroma (STR)
- `8`: Colorectal Adenocarcinoma Epithelium (TUM)

## How to Run

1. **Install Requirements**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model** (This will train the model and generate metrics):
   ```bash
   python train.py
   ```

3. **Start the Web UI**:
   Run the batch file:
   ```bash
   run_app.bat
   ```
   Or manually:
   ```bash
   streamlit run app.py
   ```
<img width="2870" height="1454" alt="image" src="https://github.com/user-attachments/assets/3466ad9f-4097-4378-8b8a-51508684f45f" />
