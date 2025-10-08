from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# Path to dataset
csv_path = Path("data/raw/creditcard.csv")
if not csv_path.exists():
    raise FileNotFoundError(f"Expected file not found: {csv_path.resolve()}")

# Load data
df = pd.read_csv(csv_path)
X = df.drop(columns=["Class"])
y = df["Class"]

# Train/test split (stratified for class imbalance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# Train baseline model (handle imbalance)
clf = LogisticRegression(max_iter=1000, class_weight="balanced")
clf.fit(X_train, y_train)

# Evaluate
y_pred  = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]
cm      = confusion_matrix(y_test, y_pred)
report  = classification_report(y_test, y_pred, digits=4)
auc     = roc_auc_score(y_test, y_proba)

print("\n=== Classification Report ===\n", report)
print("Confusion Matrix:\n", cm)
print(f"ROC AUC: {auc:.4f}")

# Save outputs
outdir = Path("outputs"); outdir.mkdir(exist_ok=True)
with open(outdir / "report.txt", "w", encoding="utf-8") as f:
    f.write("=== Classification Report ===\n")
    f.write(report + "\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(cm) + "\n")
    f.write(f"ROC AUC: {auc:.4f}\n")

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure()
plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Credit Card Fraud"); plt.legend(); plt.tight_layout()
plt.savefig(outdir / "roc_curve.png", dpi=150); plt.close()

print(f"\nSaved outputs to: {outdir.resolve()}")
