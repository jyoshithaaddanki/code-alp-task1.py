# Credit Scoring Model - CodeAlpha Task 1

# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Create a simple financial dataset
data = {
    "income": [25000, 50000, 30000, 80000, 45000, 20000, 90000, 35000, 70000, 28000,
               60000, 40000, 85000, 22000, 75000, 32000, 55000, 27000, 95000, 48000],
    "debt": [15000, 10000, 20000, 5000, 12000, 18000, 4000, 16000, 7000, 19000,
             8000, 13000, 3000, 17000, 6000, 14000, 9000, 18000, 2000, 11000],
    "payment_history": [60, 90, 55, 95, 80, 50, 98, 65, 92, 45,
                        88, 70, 96, 52, 94, 68, 85, 48, 99, 78],
    "creditworthy": [0, 1, 0, 1, 1, 0, 1, 0, 1, 0,
                     1, 1, 1, 0, 1, 0, 1, 0, 1, 1]
}

df = pd.DataFrame(data)

# Features and target
X = df[["income", "debt", "payment_history"]]
y = df["creditworthy"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Create and train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluation
print("CREDIT SCORING MODEL")
print("--------------------")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 2))
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 2))
print("Recall   :", round(recall_score(y_test, y_pred, zero_division=0), 2))
print("F1 Score :", round(f1_score(y_test, y_pred, zero_division=0), 2))
print("ROC-AUC  :", round(roc_auc_score(y_test, y_prob), 2))

# Test a new customer
new_customer = [[60000, 8000, 90]]
prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("\nNew Customer: Creditworthy")
else:
    print("\nNew Customer: Not Creditworthy")