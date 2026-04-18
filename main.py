import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

y_true =  [1,1,1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0,0,0]
y_pred =  [1,1,1,1,0,1,1,0,1,1, 0,0,1,0,0,0,1,0,0,0]

print("Actual Labels:   ", y_true)
print("Predicted Labels:", y_pred)

TP = 8
TN = 7
total = len(y_true)

manual_accuracy = (TP + TN) / total
print("\nManual Accuracy:", manual_accuracy)

accuracy = accuracy_score(y_true, y_pred)
print("Library Accuracy:", accuracy)

cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:\n", cm)

TN, FP, FN, TP = cm.ravel()

print("\nTP:", TP)
print("TN:", TN)
print("FP:", FP)
print("FN:", FN)

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)

print("\nPrecision:", precision)
print("Recall:", recall)

f1 = f1_score(y_true, y_pred)
print("F1 Score:", f1)

plt.figure()

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    xticklabels=['Predicted Negative', 'Predicted Positive'],
    yticklabels=['Actual Negative', 'Actual Positive']
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix")

plt.show()

print("\n--- Library Metrics ---")
print("Accuracy :", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall   :", recall_score(y_true, y_pred))
print("F1 Score :", f1_score(y_true, y_pred))

print("\n--- Final Analysis ---")
print("Accuracy is moderate, but may be misleading.")
print("Precision is slightly lower due to false positives.")
print("Recall is higher, meaning most positives are detected.")
print("F1 Score balances both precision and recall.")
print("F1 Score is the most reliable metric for this dataset.")
print("Model can be improved by reducing false positives.")
