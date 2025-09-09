import streamlit as st
import numpy as np
from keras.models import load_model
from keras.preprocessing import image
from PIL import Image
import os
import pandas as pd
from config import MODEL_DIR, IMG_HEIGHT, IMG_WIDTH
import re

def to_camel_case(text):
    s = text.replace("_", " ").replace("-", " ")
    s = s.title().replace(" ", " ")
    #return s[0].lower() + s[1:] if s else ""
    return s if s else ""

def load_all_models(model_names):
    return {name: load_model(os.path.join(MODEL_DIR, f"{name}.h5")) for name in model_names}

def main():
    st.title("Fish Species Classifier")
    uploaded_file = st.file_uploader("Upload a fish image", type=["jpg", "png", "jpeg"])
    model_names = ["CustomCNN", "VGG16", "ResNet50", "MobileNet", "InceptionV3"]#, "EfficientNetB0"]
    models = load_all_models(model_names)
    selected_model = st.selectbox("Choose a model for prediction", model_names)

    class_labels = [
                    "animal fish",
                    "animal fish bass",
                    "fish sea food black_sea_sprat",
                    "fish sea_food gilt_head_bream",
                    "fish sea_food hourse_mackerel",
                    "fish sea_food red_mullet",
                    "fish sea_food red_sea_bream",
                    "fish sea_food sea_bass",
                    "fish sea_food shrimp",
                    "fish sea_food striped_red_mullet",
                    "fish sea food trout"
                    ]

    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB").resize((IMG_HEIGHT, IMG_WIDTH))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        model = models[selected_model]
        preds = model.predict(img_array)[0]
        #st.write(f"preds = {preds}")
        pred_idx = np.argmax(preds)
        #st.image(img, caption="Uploaded Image", use_container_width =True)
        st.subheader(f"**Prediction:**")
        st.write(f"**Predicted Category:** {to_camel_case(class_labels[pred_idx])}")
        st.write(f"**Uploaded Image:**")
        st.image(img, width=200)
        st.write("---")
        st.write("**Confidence Scores for each of the Fish classes:**")
        rows = []
        for i, score in enumerate(preds):
            #st.write(f"{class_labels[i]}: {score:.4f}")
            rows.append([to_camel_case(class_labels[i]), f"{score:.4f}"])
        
        df = pd.DataFrame(rows, columns=["Fiash Spieces", "Score"])
        st.dataframe(df, width=350)

if __name__ == "__main__":
    main()