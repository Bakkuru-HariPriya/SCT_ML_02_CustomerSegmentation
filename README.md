# 🧠 Customer Segmentation using K-Means Clustering

## 📌 Project Overview
This project performs **Customer Segmentation** using the K-Means Clustering algorithm.  
The goal is to group customers based on their **Annual Income** and **Spending Score**, helping businesses understand customer behavior and target marketing strategies effectively.

---

## 🎯 Objective
- To divide customers into meaningful clusters
- To identify different types of customers based on spending patterns
- To use unsupervised machine learning for real-world business insight

---

## 📂 Dataset
The dataset contains the following features:
- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1–100)

Only **Annual Income** and **Spending Score** are used for clustering.

---

## 🛠️ Technologies Used
- Python
- Pandas
- Matplotlib
- Scikit-learn (KMeans)
- StandardScaler

---

## ⚙️ Workflow

### 1. Data Loading
Load dataset using Pandas.

### 2. Feature Selection
Select:
- Annual Income
- Spending Score

### 3. Feature Scaling
Normalize data using StandardScaler.

### 4. Elbow Method
Used to determine optimal number of clusters (K).

### 5. K-Means Clustering
Apply KMeans algorithm to group customers.

### 6. Visualization
Plot:
- Elbow Method graph
- Customer segmentation clusters

---

## 📊 Output

### Elbow Method Graph
Used to identify optimal clusters.

### Customer Segmentation Graph
Shows customer groups with different colors and centroids.

---

## 📁 Project Structure
