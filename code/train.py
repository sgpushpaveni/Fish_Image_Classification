import os
import numpy as np
from tensorflow.keras.callbacks import ModelCheckpoint
from .data import get_data_generators
from .models import create_cnn, get_pretrained_model
from .config import IMG_HEIGHT, IMG_WIDTH, EPOCHS, MODEL_DIR

def train_all_models():
    train_gen, val_gen, test_gen = get_data_generators()
    num_classes = train_gen.num_classes
    input_shape = (IMG_HEIGHT, IMG_WIDTH, 3)
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_names = ["CustomCNN", "VGG16", "ResNet50", "MobileNet", "InceptionV3", "EfficientNetB0"]
    histories = {}
    for name in model_names:
        if name == "CustomCNN":
            model = create_cnn(input_shape, num_classes)
        else:
            model = get_pretrained_model(name, input_shape, num_classes)

        model.compile(optimizer='adam',
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        checkpoint_path = os.path.join(MODEL_DIR, f"{name}.h5")
        checkpoint = ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, mode='max')
        print(f"Training {name} ...")
        history = model.fit(
            train_gen,
            epochs=EPOCHS,
            validation_data=val_gen,
            callbacks=[checkpoint]
        )
        histories[name] = history
    return histories