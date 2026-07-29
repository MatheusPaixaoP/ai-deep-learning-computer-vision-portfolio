# 👁️ Computer Vision: LBP Texture Descriptors vs. VGG-16 Deep Feature Extraction

![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?style=for-the-badge&logo=opencv&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Domain-Computer_Vision-blue?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/Machine_Learning-Benchmark-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

---

## 📌 Project Overview

This project presents an empirical computer vision benchmark comparing **Handcrafted Texture Descriptors (Local Binary Patterns - LBP)** against **Deep Convolutional Bottleneck Representations (VGG-16 Transfer Learning)** for image classification across multiple machine learning classifiers (KNN, SVM, Random Forest, XGBoost):

1. **Local Binary Patterns (LBP):** Handcrafted micro-texture feature extraction using rotational invariant uniform local binary pattern operators.
2. **Deep VGG-16 Representations:** Extracting 4096-dimensional FC7 bottleneck feature vectors using a pre-trained VGG-16 convolutional neural network backbone in PyTorch.
3. **Machine Learning Classifier Benchmarking:** Multi-class performance evaluation (Accuracy, F1-Score, Precision, Recall, Confusion Matrices) comparing handcrafted features vs deep visual features.

---

## 📊 Empirical Feature Benchmark Results

| Feature Representation Type | Dimensionality | Best Classifier | Top Accuracy | Feature Representation Characteristics |
| :--- | :---: | :---: | :---: | :--- |
| 🧬 **Local Binary Patterns (LBP)** | Low (Histogram bins) | SVM / Random Forest | Good baseline | Fast execution, micro-texture sensitive, invariant to monotonic illumination |
| 🧠 **Deep VGG-16 FC7 Features** | High (4,096 dimensions) | SVM (Radial) / XGBoost | **Superior Performance** | Semantic feature representation, multi-scale spatial abstractions |

---

## 📁 Repository Structure

```text
04-computer-vision-lbp-vgg-feature-extraction/
├── README.md                                                       <-- Technical Project Report
├── data/
│   ├── train_lbp_features.csv                                      <-- Lightweight LBP Training Data
│   ├── test_lbp_features.csv                                       <-- Lightweight LBP Testing Data
│   └── validation_lbp_features.csv                                 <-- Lightweight LBP Validation Data
├── notebooks/
│   ├── 01_lbp_and_vgg16_feature_extraction_classification.ipynb   <-- Feature Extraction Notebook
│   └── 02_computer_vision_model_benchmarks_and_evaluation.ipynb   <-- Model Benchmarking Notebook
└── src/
    └── vgg_feature_extractor.py                                    <-- Modular PyTorch VGG-16 Extractor Script
```

---

## 🚀 How to Run

### 1. Execute VGG-16 Feature Extractor Pipeline
```bash
python src/vgg_feature_extractor.py
```

### 2. Run Interactive Notebooks
```bash
jupyter notebook notebooks/01_lbp_and_vgg16_feature_extraction_classification.ipynb
```

---
**Author:** Matheus Paixão  
**LinkedIn:** [Matheus Paixão](https://www.linkedin.com/in/matheus-paix%C3%A3o-5803b321b/?locale=pt)  
**GitHub:** [@MatheusPaixaoP](https://github.com/MatheusPaixaoP)
