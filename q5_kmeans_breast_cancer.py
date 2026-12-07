"""Q5: K-Means clustering on the Wisconsin Breast Cancer dataset."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# 1. Load
data = load_breast_cancer()
X, y = data.data, data.target  # y: 0 = malignant, 1 = benign (NOT used for clustering)
print("Shape:", X.shape)

# 2. Scale (K-Means uses distances, so large-scale features would dominate without this)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3-4. K-Means with 2 clusters
km = KMeans(n_clusters=2, n_init=10, random_state=42)
labels = km.fit_predict(X_scaled)
print("Cluster sizes:", dict(zip(*np.unique(labels, return_counts=True))))
print("First 20 assignments:", labels[:20])

# 5. Centroids (in scaled space and converted back to the original units)
centroids_orig = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=data.feature_names)
print("\nCentroids in original units (first 6 features):")
print(centroids_orig.iloc[:, :6].round(2).to_string())

# 6. Visualize in 2-D using PCA
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_scaled)
cent_2d = pca.transform(km.cluster_centers_)
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
ax[0].scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="coolwarm", s=15, alpha=0.7)
ax[0].scatter(cent_2d[:, 0], cent_2d[:, 1], c="black", marker="X", s=250, label="Centroids")
ax[0].set_title("K-Means clusters"); ax[0].legend()
ax[1].scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="coolwarm", s=15, alpha=0.7)
ax[1].set_title("Actual diagnosis (0 = malignant, 1 = benign)")
for a in ax:
    a.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)")
    a.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)")
plt.tight_layout()
plt.savefig("outputs/q5_kmeans_clusters.png", dpi=150)
plt.show()

# 7. Compare clusters with the real diagnosis
print("\nCluster vs diagnosis:")
print(pd.crosstab(pd.Series(labels, name="Cluster"), pd.Series(data.target_names[y], name="Diagnosis")))

# Cluster numbers are arbitrary, so take the better of the two possible matchings
acc = max(np.mean(labels == y), np.mean(labels != y))

# 8. Evaluation
print(f"\nAdjusted Rand Index : {adjusted_rand_score(y, labels):.3f}  (1 = perfect, 0 = random)")
print(f"Silhouette score    : {silhouette_score(X_scaled, labels):.3f}  (no labels needed)")
print(f"Matching accuracy   : {acc * 100:.2f}%")
print(f"Inertia             : {km.inertia_:.1f}")

print("""
Analysis:
- Without ever seeing the diagnosis, K-Means separates malignant and benign cases well (about 91% match).
- Scaling is essential. Without it, 'area' (values in the thousands) would decide the clusters alone.
- The silhouette score is modest, which means the two groups overlap in the borderline cases.
- Clustering is unsupervised: it finds groups, not diagnoses. It is not a replacement for a trained classifier.
""")
