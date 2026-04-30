# 🛍️ E-Commerce ML & Recommendation System

## 📌 Overview

This project is an **end-to-end machine learning system** built on a real-world e-commerce dataset.
It combines **supervised learning, unsupervised learning, recommendation systems, and an interactive web app (Streamlit)** into one unified pipeline.

---

## 🌐 Live Demo

🚀 **Try the App Here:**
👉 https://ecommerce-ml-recommendation-system-eviiq4rukexdffevzscm94.streamlit.app/

---

## 🎯 Objectives

* Predict product review scores (Regression)
* Classify good vs bad reviews (Classification)
* Discover hidden patterns using clustering (Unsupervised Learning)
* Recommend similar products (Recommendation System)
* Visualize model performance and insights
* Provide an **interactive UI using Streamlit**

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
* **Streamlit (for UI & deployment)**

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
* ✅ Interactive web app (Streamlit UI)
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
├── app.py              ← Streamlit App
├── main.py             ← Core ML pipeline
├── requirements.txt
└── README.md
```

---

## 🔄 Workflow

```
Data Loading → Merging → Preprocessing → Feature Engineering
→ Train/Test Split → ML Pipelines → Evaluation
→ Clustering → Recommendation → Visualization → Results Export
→ Streamlit UI (Interactive App)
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

## 🌐 Streamlit Web App

An interactive dashboard built using Streamlit that allows users to:

* 📊 View model performance metrics
* 📈 Explore visualizations
* 🔮 Input values for prediction
* 🎯 Get product recommendations
* 📉 Analyze clustering results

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

---

## ▶️ Run ML Pipeline

```
python main.py
```

---

## ▶️ Run Streamlit App

```
streamlit run app.py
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
Final results reflect **realistic and reliable model performance**.

---

## 🚀 Future Improvements

* Hyperparameter tuning (GridSearchCV)
* Cross-validation
* Advanced recommendation (collaborative filtering)
* Enhanced UI/UX (custom styling)
* Cloud deployment optimization

---

## 👨‍💻 Author

**Akash JP**

---

## ⭐ Final Note

This project demonstrates a **complete ML lifecycle with an interactive application layer**, making it suitable for:

* Portfolio projects
* Interviews
* Real-world ML system design

---
