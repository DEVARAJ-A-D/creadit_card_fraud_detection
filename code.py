# =======================
# Train RandomForest Model (3 features)
# =======================
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import pickle

# Load dataset
df = pd.read_csv("creditcard.csv")  # path to your CSV

# Use only 3 features
features = ['V1', 'V2', 'Amount']
X = df[features]
y = df['Class']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Train RandomForest
rf = RandomForestClassifier(
    n_estimators=200,
    class_weight='balanced',  # handle imbalance
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# Evaluate
y_pred = rf.predict(X_test)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))
print("F1-score:", f1_score(y_test, y_pred))

# Save model
pickle.dump(rf, open("fraud_model.pkl", "wb"))
print("Model saved as fraud_model.pkl")
