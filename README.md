# 🩺 AI-Based Skin Disease Classification Using Deep Learning

## 📌 Project Overview

The **AI-Based Skin Disease Classification Using Deep Learning** project aims to develop an intelligent system that can classify skin diseases from uploaded skin images using deep learning techniques.

The system uses Convolutional Neural Networks (CNN) and MobileNet-based architectures to analyze skin images and predict the possible skin disease category.

The project also includes dataset preparation, preprocessing, model training, evaluation, and performance comparison.

## 🎯 Objectives

- Develop a deep learning-based skin disease classification system.
- Preprocess and organize skin image datasets.
- Train and evaluate CNN-based classification models.
- Implement MobileNet for efficient image classification.
- Compare model performance using evaluation metrics.
- Provide an easy-to-use interface for skin disease prediction.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Deep Learning:** TensorFlow / Keras
- **Machine Learning:** CNN, MobileNet
- **Image Processing:** OpenCV, PIL
- **Data Processing:** NumPy, Pandas
- **Data Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit (if used in app.py)

## 📂 Project Structure

```text
AI-Based-Skin-Disease-Classification/
│
├── app.py
├── train.py
├── train_mobilenet.py
├── prepare_dataset.py
├── split_dataset.py
├── evaluate_model.py
├── evaluate_clean_model.py
├── compare_models.py
├── confusion_matrix.py
├── confusion_matrix_mobilenet.py
├── check_dataset.py
├── check_leakage.py
├── create_clean_dataset.py
├── verify_clean_dataset.py
│
├── requirements.txt
├── notebooks/
│
├── dataset/
├── dataset_clean/
├── dataset_split/
├── raw_dataset/
│
├── models/
├── models_mobilenet/
├── models_old/
│
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/jahnavidumpala14-cloud/AI-Based-Skin-Disease-Classification.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Based-Skin-Disease-Classification
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🚀 How to Run the Project

### Step 1: Prepare the Dataset

```bash
python prepare_dataset.py
```

### Step 2: Split the Dataset

```bash
python split_dataset.py
```

### Step 3: Train the CNN Model

```bash
python train.py
```

### Step 4: Train the MobileNet Model

```bash
python train_mobilenet.py
```

### Step 5: Evaluate the Models

```bash
python evaluate_model.py
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

*Note: Run the application using Streamlit only if app.py is implemented with Streamlit. Dataset preparation and training commands should be adjusted to match your actual workflow.*

## 📊 Model Evaluation

The models can be evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

These metrics help assess the classification performance of the trained models.

## 🌟 Key Features

- Automated skin image classification.
- Deep learning-based prediction.
- CNN and MobileNet model implementation.
- Dataset preprocessing and splitting.
- Model performance comparison.
- Confusion matrix visualization.
- User-friendly prediction interface.

## 🔮 Future Enhancements

- Improve classification accuracy with larger and more diverse datasets.
- Add more skin disease categories.
- Deploy the application as a web-based platform.
- Optimize model performance for faster predictions.
- Integrate explainable AI techniques such as Grad-CAM.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. It is not a substitute for professional medical diagnosis, clinical evaluation, or treatment. Predictions should not be used to make medical decisions.

## 👩‍💻 Author

**Jahnavi Dumpala**

GitHub: [@jahnavidumpala14-cloud](https://github.com/jahnavidumpala14-cloud)

---

⭐ If you find this project interesting, consider giving the repository a star!
