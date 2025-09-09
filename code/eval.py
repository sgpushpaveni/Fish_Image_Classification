import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from .config import MODEL_DIR, REPORTS_DIR
from .data import get_data_generators

def evaluate_and_report(model_names):
    _, _, test_gen = get_data_generators()
    os.makedirs(REPORTS_DIR, exist_ok=True)
    reports = {}
    for name in model_names:
        model_path = os.path.join(MODEL_DIR, f"{name}.h5")
        model = load_model(model_path)
        preds = model.predict(test_gen)
        y_true = test_gen.classes
        y_pred = np.argmax(preds, axis=1)
        class_names = list(test_gen.class_indices.keys())
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        cm = confusion_matrix(y_true, y_pred)
        reports[name] = {
            "classification_report": report,
            "confusion_matrix": cm
        }
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix for {name}')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.savefig(os.path.join(REPORTS_DIR, f'cm_{name}.png'))
        plt.close()
    return reports