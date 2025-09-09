# Details notes on Fish Image Classification: 

## Data Preprocessing & Augmentation

- **Rescaling:** All image pixel values are scaled to the [0, 1] range for better model performance.
    ```python
    ImageDataGenerator(rescale=1./255)
    ```
- **Augmentation:** Techniques like rotation, zoom, and flipping are applied to artificially expand the dataset and prevent overfitting.
    ```python
    ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True
    )
    ```
    **ImageDataGenerator** is a class in Tensorflow/Keras's preprocessing.image module designed for real-time data augmentation and preprocessing of image data. It allows for applying various transformations to images on the fly during model training, which can help in preventing overfitting and improving model generalization.

    **ImageDataGenerator(rescale=1./255)** function in Keras is used to normalize the of [0, 255] to a new range of [0, 1]
---

- **Directory Structure Example:**
    ```
    data/
      train/
        salmon/
        tuna/
        ...
      val/
        salmon/
        tuna/
        ...
      test/
        salmon/
        tuna/
        ...
    ```

---

## Models Used

### 3.1 Custom CNN (from Scratch)
- Built using several convolutional and pooling layers.
- Ends with dense (fully connected) layers for classification.
- Useful as a baseline.

### 3.2 Pre-trained Models (Transfer Learning)
- **VGG16**
- **ResNet50**
- **MobileNet**
- **InceptionV3**
- **EfficientNetB0**
- These models are pre-trained on ImageNet, so they already know a lot about image features.
- Transfer learning with pre-trained models can leverage knowledge from large-scale data (ImageNet) to improve accuracy and reduce training time
- Train them on given fish dataset

**Note:** For all models, the final layer is changed to output the number of fish classes.

---

## Training & Saving

- **Compile:** Use Adam optimizer, categorical cross-entropy loss (for multi-class), and track accuracy.
- **Callbacks:** The best model (by validation accuracy) is saved automatically:
    ```python
    ModelCheckpoint('best_model.h5', monitor='val_accuracy', save_best_only=True)
    ```
- **Repeat for each model:** Custom CNN + 5 pre-trained models.

---

## Evaluation

- **Metrics Used:**
    - **Accuracy:** % of correct predictions.
    - **Precision:** Of all predicted as a class, how many were correct.
    - **Recall:** Of all actual members of a class, how many did we find.
    - **F1-Score:** Harmonic mean of precision and recall.
    - **Confusion Matrix:** Shows where the model gets confused between classes.

- **Visualization:** Training history (accuracy & loss graphs) and confusion matrices are created to help understand model behavior.

---

## Streamlit App (Deployment)

- **Purpose:** Allows users to upload fish images and get instant predictions.
- **Features:**
    - Upload an image via web interface.
    - Choose which model to use (CNN, VGG16, etc.).
    - App shows the predicted fish species and the model's confidence scores.

---

# Theoretical Concepts of CNN and Pre-trained Models 


## 1. Convolutional Neural Network (CNN) from Scratch

- **What is it?**  
  A CNN is a deep learning model specifically designed for image data. It automatically learns spatial hierarchies of features through convolutional layers.

- **Key Components:**
  - **Convolutional Layers:** Apply filters to extract features (edges, shapes, textures).
  - **Pooling Layers:** Reduce spatial dimensions and retain important info (e.g., max pooling).
  - **Flatten & Dense Layers:** Convert the 2D feature maps into a 1D vector and perform classification.

- **How it works:**  
  The CNN learns patterns unique to each fish species (fin shape, color, body pattern) by scanning over the images and adjusting its filters during training.
    - **Convolutional block:** This is the core of a CNN. It consists of a Conv2D layer to apply filters, a ReLU activation function for non-linearity, and a MaxPooling2D layer to downsample the feature map.
    - **Dense layers:** After the convolutional blocks, we must Flatten the output to feed it into a fully connected Dense layer for classification.
    - **Output layer:** The final Dense layer has a number of neurons equal to the number of classes and uses a softmax activation function to produce probability score

- **Sample architecture representation:**
  ![alt text](image.png)

---

## 2. Pre-trained Models (Transfer Learning)

All these models are deep CNNs initially trained on the large ImageNet dataset. Using them for a new task (“transfer learning”) helps leverage their learned features for fish classification, even with a modest fish dataset.

### a) **VGG16 - Visual Geometry Group of the University of Oxford**
- **Architecture:**  
  Consists of 16 layers with small 3x3 convolutional kernels and 2x2 max pooling. Simple and uniform design.
- **Strength:**  
  Learns hierarchical features, from simple edges in early layers to complex shapes in deeper layers.
- **Application:**  
  For fish images, VGG16 can capture shape and texture cues distinguishing species.

### b) **ResNet50**
- **Architecture:**  
  50 layers deep, uses “residual connections” (shortcut connections) to allow gradients to flow through very deep networks.
- **Strength:**  
  Solves the vanishing gradient problem, allowing deeper and more accurate models.
- **Application:**  
  Helps in learning fine-grained differences between fish classes by leveraging depth and skip connections.

### c) **MobileNet**
- **Architecture:**  
  Lightweight model optimized for mobile and embedded devices. Uses “depthwise separable convolutions” for efficiency.
- **Strength:**  
  Fast and less resource-intensive, suitable for real-time or deployment scenarios.
- **Application:**  
  Can be used for fish classification on phones or devices with limited hardware.

### d) **InceptionV3**
- **Architecture:**  
  Uses “Inception modules” that perform multiple convolutions with different sizes in parallel and concatenate their outputs.
- **Strength:**  
  Efficiently captures multi-scale features and reduces computational cost.
- **Application:**  
  Good for datasets where fish species may differ at various scales (size, detail).

### e) **EfficientNetB0**
- **Architecture:**  
  Uses a novel “compound scaling” method to balance network depth, width, and resolution. Highly efficient.
- **Strength:**  
  Achieves high accuracy with fewer parameters.
- **Application:**  
  Delivers strong performance even if the fish dataset is not very large.

---

## 3. How do These Models Work with the Fish Image Dataset?

### **Step-by-Step Workflow:**
1. **Preprocessing:**  
   Images are resized, normalized, and augmented to increase data diversity.
2. **Feature Extraction:**  
   - For CNN from scratch: The network learns features directly from the fish images.
   - For pre-trained models: The early layers use generic features (edges, colors), while later layers are fine-tuned to recognize fish-specific patterns.
3. **Classification:**  
   The final layers output the probability of each fish class. The class with the highest probability is selected as the prediction.
4. **Fine-tuning:**  
   The pre-trained models are “unfrozen” partially or fully and trained further on the fish dataset to adapt to its specific features.
5. **Evaluation:**  
   Metrics such as accuracy, precision, recall, F1-score, and confusion matrix are used to assess performance.

---

## 4. Why Use Transfer Learning?

- **Faster Training:** Already knows basic image features.
- **Better Accuracy:** Leverages knowledge from huge datasets.
- **Works with Small Datasets:** Especially useful when labeled fish images are limited.

---


## 5. Key Learnings

- **Data augmentation** improves model robustness.
- **Transfer learning** allows us to use powerful pre-trained models for new tasks.
- **Evaluation metrics** beyond accuracy are important for multi-class problems.
- **Model deployment** with Streamlit makes AI accessible to non-coders.

---

