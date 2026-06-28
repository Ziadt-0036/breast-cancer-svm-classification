# Breast Cancer Diagnostic Classification using Support Vector Machines (SVM)

A comprehensive machine learning pipeline that applies Support Vector Machines (SVM) to the Wisconsin Diagnostic Breast Cancer (WDBC) dataset to classify tumors as benign or malignant.

## Project Overview
This project demonstrates an end-to-end data science workflow for binary classification on medical diagnostic records. It explores how shifting core SVM hyperparameters (such as regularization parameters $C$ and the Radial Basis Function kernel gamma coefficients) impacts model decision boundaries and overall predictive performance.

### Key Pipeline Elements Implemented:
* **Automated Data Ingestion:** Programmatically fetching the raw data vector streams directly from the UCI Machine Learning Repository.
* **Feature Selection:** Utilizing `SelectKBest` with statistical score functions to isolate the top predictive features and avoid multidimensional overfitting.
* **Model Training & Hyperparameter Tuning:** Building and comparing Linear SVM and non-linear RBF (Radial Basis Function) SVM structures across distinct scaling constraints ($C=1$ vs. $C=100$).
* **Performance Evaluation:** Validating predictive stability boundaries using precision, recall, F1-scores, and localized Confusion Matrices.
* **Decision Boundary Visualization:** Constructing custom meshgrids with Matplotlib to visually plot the non-linear classification boundaries across feature dimensions.

## Repository Structure
```text
├── breast-cancer.ipynb        # Core Jupyter notebook containing the full SVM pipeline
├── requirements.txt           # Environment library setup dependencies
└── README.md                  # Detailed portfolio documentation (this file)