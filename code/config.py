import os

# Paths
DATA_DIR = "data"  # Root data directory
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")
MODEL_DIR = os.path.join(r'F:\guvi\Capstone Projects\git projects\fish-classification\fish_classification', "models")
REPORTS_DIR = "reports"

# Image parameters
IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32

# Training parameters
EPOCHS = 20