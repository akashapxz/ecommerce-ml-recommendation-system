# 🛍️ E-Commerce ML & Recommendation System

## 📌 Overview

This project is an **end-to-end machine learning system** built on a real-world e-commerce dataset.
It combines **supervised learning, unsupervised learning, and recommendation systems** into one unified pipeline.

---

## 🎯 Objectives

* Predict product review scores (Regression)
* Classify good vs bad reviews (Classification)
* Discover hidden patterns using clustering (Unsupervised Learning)
* Recommend similar products (Recommendation System)
* Visualize model performance and insights

---

## 📂 Dataset

Dataset used: **Olist Brazilian E-Commerce Dataset**

Includes:

* Orders data
* Order items
* Product details
* Customer reviews

---

## ⚙️ Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Matplotlib

---

## 🧠 Key Features

* ✅ Data preprocessing & merging from multiple sources
* ✅ Feature engineering (time-based + derived features)
* ✅ Scikit-learn Pipelines
* ✅ Classification & Regression models
* ✅ Clustering using KMeans
* ✅ Recommendation system using cosine similarity
* ✅ Model evaluation (Accuracy, Precision, Recall, F1, RMSE, R²)
* ✅ Visualization of results
* ✅ Structured output storage (`results.json`)

---

## 🏗️ Project Structure

```
ecommerce_ml_project/
│
├── data/
│   └── olist/
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── pipelines.py
│   ├── models.py
│   ├── clustering.py
│   ├── recommender.py
│   ├── evaluation.py
│   ├── visualization.py
│
├── outputs/
│   ├── plots/
│   └── results.json
│
├── main.py
├── requirements.txt
└── README.md
```

---

## 🔄 Workflow

```
Data Loading → Merging → Preprocessing → Feature Engineering
→ Train/Test Split → ML Pipelines → Evaluation
→ Clustering → Recommendation → Visualization → Results Export
```

---

## 🤖 Models Used

### Classification

* Random Forest Classifier

### Regression

* Random Forest Regressor

### Unsupervised

* KMeans Clustering

---

## 📊 Evaluation Metrics

### Classification

* Accuracy
* Precision
* Recall
* F1 Score

### Regression

* MSE
* RMSE
* R² Score

---

## 📈 Outputs

### 🔹 Plots (`outputs/plots/`)

* Confusion Matrix
* Feature Importance
* Model Comparison
* Clustering Visualization
* Data Distribution

### 🔹 Results (`results.json`)

* Model metrics
* Cluster distribution
* Product recommendations

---

## ▶️ How to Run

### 1. Clone repository

```
git clone <your-repo-link>
cd ecommerce_ml_project
```

### 2. Create virtual environment

```
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

### 4. Run project

```
python main.py
```

---

## 📊 Sample Results

* Classification Accuracy: ~70–85%
* Regression R² Score: ~0.85+
* Meaningful product recommendations
* Clustered product groups

---

## ⚠️ Important Insight

Initial model showed **100% accuracy due to data leakage**, which was fixed by removing target-related features.
Final results reflect **realistic model performance**.

---

## 🚀 Future Improvements

* Hyperparameter tuning (GridSearchCV)
* Cross-validation
* Advanced recommendation (collaborative filtering)
* Dashboard (Streamlit)
* Model deployment

---

## 👨‍💻 Author

**Akash JP**

---

## ⭐ Final Note

This project demonstrates a **complete ML lifecycle**, from raw data to insights and recommendations, making it suitable for **portfolio, interviews, and real-world applications**.
