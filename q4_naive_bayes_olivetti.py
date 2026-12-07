"""Q4: Naive Bayes classifier on the Olivetti Faces dataset."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

# 1. Load (downloads about 1.4 MB on first run)
faces = fetch_olivetti_faces(shuffle=True, random_state=42)
print("Images:", faces.images.shape, "| Classes (people):", len(np.unique(faces.target)))

# 2. Preprocess: each 64x64 image is flattened to 4096 pixel values in [0, 1] (already scaled)
X, y = faces.data, faces.target
print("Feature matrix:", X.shape)

# 3. Split (stratified: each person appears in both train and test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# 4-5. Gaussian Naive Bayes (pixel values are continuous)
nb = GaussianNB()
nb.fit(X_train, y_train)

# 6-7. Predict and score
y_pred = nb.predict(X_test)
print(f"\nAccuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("Actual   :", y_test[:20])
print("Predicted:", y_pred[:20])

# 8. Show 10 test faces with actual vs predicted labels
fig, axes = plt.subplots(2, 5, figsize=(13, 6))
for ax, img, a, p in zip(axes.ravel(), X_test[:10], y_test[:10], y_pred[:10]):
    ax.imshow(img.reshape(64, 64), cmap="gray")
    ax.set_title(f"Actual: {a}\nPred: {p}", color="green" if a == p else "red")
    ax.axis("off")
plt.suptitle("Naive Bayes on Olivetti faces (green = correct, red = wrong)")
plt.tight_layout()
plt.savefig("outputs/q4_nb_predictions.png", dpi=150)
plt.show()

print("""
Observations:
- Naive Bayes assumes every pixel is independent given the person. This is false (neighbouring
  pixels are strongly linked), so it is a weak model for faces.
- With only 10 images per person (about 7 in training), the per-pixel mean and variance are
  estimated from very little data.
- Still, accuracy is well above random guessing (2.5% for 40 people).
- Reducing the pixels with PCA first usually improves the accuracy.
""")
