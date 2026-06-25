# Unsupervised Learning: Clustering Techniques

## 1. Introduction
Clustering is an unsupervised machine learning technique used to group similar data points together without using labeled output data. In this project, three clustering algorithms were explored: K-Means, Hierarchical Clustering, and DBSCAN. The aim was to identify customer segments in the Mall Customers dataset based on annual income and spending score.

## 2. Dataset
The Mall Customers dataset contains customer information such as age, annual income, and spending score. For clustering, the following features were selected:
- Annual Income (k$)
- Spending Score (1-100)

These features are suitable for identifying customer groups based on purchasing behavior.

## 3. K-Means Clustering
K-Means clustering partitions the data into a predefined number of clusters by minimizing the distance between data points and cluster centroids.

### Steps followed:
1. Selected Annual Income and Spending Score features.
2. Scaled the data using StandardScaler.
3. Used the Elbow Method to determine the optimal number of clusters.
4. Applied K-Means with 5 clusters.

### Observation:
K-Means produced clear customer groups, which can be interpreted as high-income/high-spending, low-income/low-spending, and other spending behavior groups.

## 4. Hierarchical Clustering
Hierarchical clustering creates nested clusters by merging the closest points step by step. A dendrogram was used to visualize cluster formation.

### Observation:
Hierarchical clustering produced results similar to K-Means, but it also provided a useful visual representation of how clusters are formed.

## 5. DBSCAN
DBSCAN groups data points based on density and identifies noise points.

### Observation:
DBSCAN was useful for identifying dense regions and outliers, but in this dataset it was less visually clean compared to K-Means.

## 6. Comparison of Algorithms

| Algorithm | Strengths | Weaknesses | Best Use Case |
|----------|-----------|------------|---------------|
| K-Means | Simple, fast, works well on spherical clusters | Need to choose K in advance | Customer segmentation |
| Hierarchical Clustering | Dendrogram helps visualize cluster formation | Slower on large datasets | Small to medium datasets |
| DBSCAN | Detects noise and irregular clusters | Sensitive to parameter choice | Outlier detection, irregular shapes |

## 7. Evaluation
Silhouette Score was used to compare clustering quality. Higher silhouette scores indicate better-defined clusters.

## 8. Conclusion
Among the three clustering algorithms, K-Means performed best for this dataset because the customer groups were clearly separated and visually interpretable. Hierarchical clustering also performed well and provided useful insights through the dendrogram. DBSCAN was effective for density-based grouping but less suitable for this particular customer segmentation problem.