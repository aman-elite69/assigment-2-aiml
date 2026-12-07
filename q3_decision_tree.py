"""Q3: Decision Tree classifier on the Breast Cancer dataset."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1-2. Load and explore
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target
print("Shape:", X.shape)
print("Classes:", {0: "malignant", 1: "benign"})
print("Class counts:", {"malignant": int(np.bincount(y)[0]), "benign": int(np.bincount(y)[1])})
print("First 5 features:", [str(f) for f in data.feature_names[:5]], "\n")

# 3. Split (stratified keeps the class ratio the same in train and test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4-5. Build and train (max_depth=3 keeps the tree readable and reduces overfitting)
clf = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)
clf.fit(X_train, y_train)

# 6. Visualize
plt.figure(figsize=(20, 10))
plot_tree(clf, feature_names=data.feature_names, class_names=data.target_names, filled=True, rounded=True, fontsize=9)
plt.title("Decision Tree (max_depth=3)")
plt.savefig("outputs/q3_decision_tree.png", dpi=150, bbox_inches="tight")
plt.show()

# 7. Evaluate
y_pred = clf.predict(X_test)
print(f"Test accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Train accuracy: {clf.score(X_train, y_train):.4f}")
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=data.target_names))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=data.target_names, cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("outputs/q3_confusion_matrix.png", dpi=150)
plt.show()

imp = pd.Series(clf.feature_importances_, index=data.feature_names).sort_values(ascending=False)
print("Top features:\n", imp.head(5).round(3).to_string())

# 8. Classify a new sample (average values of all training patients)
new_sample = X_train.mean().to_frame().T
pred = clf.predict(new_sample)[0]
proba = clf.predict_proba(new_sample)[0]
print(f"\nNew sample (mean of training data) -> predicted class: {data.target_names[pred]}")
print("Class probabilities:", {"malignant": round(float(proba[0]), 3), "benign": round(float(proba[1]), 3)})

print("""
Observations:
- The tree reaches high accuracy (about 90-95%) using only a few features. 'worst radius' is by far
  the most important one, followed by 'worst concave points' (see the importance list above).
- In cancer screening, false negatives (malignant predicted as benign) are the costly mistake,
  so check recall for 'malignant' in the report, not only accuracy.
- One decision tree can change a lot with a different split; accuracy from one split is only an estimate.
""")
