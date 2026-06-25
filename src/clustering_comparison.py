import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# -----------------------------
# Create images folder if needed
# -----------------------------
os.makedirs("../images", exist_ok=True)

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("../data/Mall_Customers.csv")

print("First 5 rows:")
print(df.head())

print("\nColumns:")
print(df.columns)

# -----------------------------
# Select features for clustering
# -----------------------------
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# -----------------------------
# Scale features
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# Elbow Method for KMeans
# -----------------------------
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.savefig("../images/elbow_method.png")
plt.show()

# -----------------------------
# K-Means Clustering
# -----------------------------
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

df['KMeans_Cluster'] = kmeans_labels

plt.figure(figsize=(8, 6))
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=kmeans_labels)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("K-Means Clustering")
plt.savefig("../images/kmeans_clusters.png")
plt.show()

# -----------------------------
# Hierarchical Clustering
# -----------------------------
linked = linkage(X_scaled, method='ward')

plt.figure(figsize=(10, 6))
dendrogram(linked)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.savefig("../images/hierarchical_dendrogram.png")
plt.show()

hc = AgglomerativeClustering(n_clusters=5)
hc_labels = hc.fit_predict(X_scaled)

df['Hierarchical_Cluster'] = hc_labels

plt.figure(figsize=(8, 6))
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=hc_labels)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Hierarchical Clustering")
plt.savefig("../images/hierarchical_clusters.png")
plt.show()

# -----------------------------
# DBSCAN
# -----------------------------
dbscan = DBSCAN(eps=0.5, min_samples=5)
dbscan_labels = dbscan.fit_predict(X_scaled)

df['DBSCAN_Cluster'] = dbscan_labels

plt.figure(figsize=(8, 6))
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=dbscan_labels)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("DBSCAN Clustering")
plt.savefig("../images/dbscan_clusters.png")
plt.show()

# -----------------------------
# Silhouette Scores
# -----------------------------
print("\n--- Silhouette Scores ---")

if len(set(kmeans_labels)) > 1:
    print("K-Means:", silhouette_score(X_scaled, kmeans_labels))

if len(set(hc_labels)) > 1:
    print("Hierarchical:", silhouette_score(X_scaled, hc_labels))

# DBSCAN may include noise points (-1), so check carefully
dbscan_unique = set(dbscan_labels)
if len(dbscan_unique - {-1}) > 1:
    print("DBSCAN:", silhouette_score(X_scaled, dbscan_labels))

# -----------------------------
# Save clustered dataset
# -----------------------------
df.to_csv("../data/clustered_mall_customers.csv", index=False)

print("\nClustered dataset saved as data/clustered_mall_customers.csv")
print("Images saved in images/ folder")