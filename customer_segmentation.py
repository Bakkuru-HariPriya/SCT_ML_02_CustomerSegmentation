import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -------------------------
# Load dataset
# -------------------------
file_path = os.path.join("dataset", "Mall_Customers.csv")
df = pd.read_csv(file_path)

print("Dataset loaded successfully")
print(df.head())

# -------------------------
# Features
# -------------------------
X = df.iloc[:, [3, 4]].values

# -------------------------
# Scaling
# -------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------
# Elbow Method
# -------------------------
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Clusters")
plt.ylabel("WCSS")
plt.savefig("screenshots/elbow_method.png")

# IMPORTANT: do NOT block execution
plt.close()

print("Elbow graph saved")

# -------------------------
# KMeans model
# -------------------------
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X_scaled)

# -------------------------
# Cluster plot
# -------------------------
plt.figure(figsize=(8,6))

for i in range(5):
    plt.scatter(
        X_scaled[y_kmeans == i, 0],
        X_scaled[y_kmeans == i, 1],
        label=f"Cluster {i+1}"
    )

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200,
    c='black',
    label='Centroids'
)

plt.title("Customer Segmentation")
plt.legend()

plt.savefig("screenshots/customer_clusters.png")
plt.close()

print("Cluster graph saved")
print("DONE SUCCESSFULLY")