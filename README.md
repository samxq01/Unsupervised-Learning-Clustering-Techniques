# Week 4 Task 1 - Unsupervised Learning: Clustering Techniques

## Objective
This project explores unsupervised learning techniques using clustering algorithms. The goal is to group mall customers into meaningful segments based on their annual income and spending score.

## Algorithms Used
- K-Means Clustering
- Hierarchical Clustering
- DBSCAN

## Dataset
Mall Customers dataset

## Project Structure
- `data/` → raw and clustered datasets
- `notebooks/` → Jupyter notebook with clustering analysis
- `src/` → Python script for clustering comparison
- `images/` → saved visualizations
- `report/` → project report

## Steps Performed
1. Loaded the Mall Customers dataset
2. Selected relevant features
3. Standardized the data
4. Used the Elbow Method to choose K for K-Means
5. Applied K-Means, Hierarchical Clustering, and DBSCAN
6. Compared clustering performance using silhouette scores
7. Saved clustered dataset and plots

## Output Files
- `clustered_mall_customers.csv`
- `elbow_method.png`
- `kmeans_clusters.png`
- `hierarchical_dendrogram.png`
- `hierarchical_clusters.png`
- `dbscan_clusters.png`

## Tools & Libraries
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- SciPy
- Jupyter Notebook

## Author
Samuvel Raj R