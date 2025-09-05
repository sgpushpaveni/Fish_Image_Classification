# Multiclass Fish Image Classification

## Approach

- **Data Preprocessing & Augmentation:** Images are rescaled to [0, 1]. Augmentation (rotation, zoom, flipping) for robust training.
- **Model Training:** 
    - Custom CNN and five pre-trained models: VGG16, ResNet50, MobileNet, InceptionV3, EfficientNetB0.
    - Fine-tuning applied to pre-trained models.
    - Best model saved as `.h5`.
- **Evaluation:** Metrics (accuracy, precision, recall, F1, confusion matrix) compared. Training history visualized.
- **Deployment:** Streamlit app for fish image upload, prediction, and confidence display.

## How to Run

1. **Prepare Data:** 
    Organize images in `/data/train`, `/data/val`, `/data/test` by class.

2. **Install Requirements:**
    ```
    pip install tensorflow streamlit scikit-learn matplotlib seaborn pillow
    ```
    Install the requirements if these are not available in the system

3. **Train Models:**
    Train the models using the method "train_all_models" in the models_training.ipynb file

4. **Evaluate Models:**
    Train the models using the method "evaluate_and_report" in the models_training.ipynb file 

5. **Run Streamlit App:**
    ```
    streamlit run app.py
    ```

## Results

- Visualizations and reports in `/reports`.
- Example confusion matrices and training curves included.
