import tensorflow as tf
from tensorflow.keras import layers, models, applications

def create_cnn(input_shape, num_classes):
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D(2,2),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def get_pretrained_model(name, input_shape, num_classes):
    base_model = {
        "VGG16": applications.VGG16,
        "ResNet50": applications.ResNet50,
        "MobileNet": applications.MobileNet,
        "InceptionV3": applications.InceptionV3,
        "EfficientNetB0": applications.EfficientNetB0,
    }[name](include_top=False, weights='imagenet', input_shape=input_shape)
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model