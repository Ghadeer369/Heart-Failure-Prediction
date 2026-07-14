# Heart Failure Prediction

This project is part of the "Applied Machine Learning" course (CCDS 322). It focuses on building and evaluating machine learning models to predict mortality risk in patients with heart failure based on clinical records.

## 🚀 Project Overview
Cardiovascular diseases are a leading global health concern. This project leverages machine learning to facilitate early detection and management of heart failure by analyzing key clinical features.

## 🛠 Tech Stack
- **Language:** Python
- **Libraries:** - `Scikit-learn` (for ML modeling)
  - `Pandas` & `NumPy` (for data manipulation)
  - `Matplotlib` & `Seaborn` (for data visualization)

## 📊 Key Findings
After conducting Exploratory Data Analysis (EDA) and comparing three different classification models, we achieved the following:
- **Best Performer:** The **Random Forest** model reached an accuracy of **86%** when trained on an oversampled dataset.
- **Model Comparison:** We tested Random Forest, Logistic Regression, and Decision Tree. All models showed significant performance improvements when addressing class imbalance through oversampling.

## 💡 Reflection & Learnings
During this project, we faced challenges in dealing with class imbalance within the clinical data. Implementing oversampling techniques was a valuable learning experience; it helped us understand how preprocessing choices directly impact model reliability in real-world healthcare scenarios.

## 🔗 Dataset
The data used in this project is sourced from the [Heart Failure Clinical Records Dataset on Kaggle](https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data/data).

## 📁 Repository Structure
- `FinPROJECT.py`: The complete source code including data exploration and model training.
- `ML_project.pdf`: Our project presentation covering methodology, analysis, and ethical considerations.
- `heart_failure_clinical_records_dataset.csv`: The clinical dataset.
- `requirements.txt`: Project dependencies.

## ⚖️ Ethical Considerations
We emphasize the ethical responsibility of developing AI models for healthcare, ensuring that our approach remains both accurate and socially responsible.

---
*Project Team: Rahaf Ahmed, Ruba Alghamdi, Ghadeer Hamdi.*
