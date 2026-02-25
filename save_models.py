import pandas as pd 
import numpy as np
import pickle
import os
import json
import hashlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Create required directories
os.makedirs('models', exist_ok=True)
os.makedirs('static', exist_ok=True)

# Load dataset
dataset_path = 'telstra_network_fault_severity.csv'
df = pd.read_csv(dataset_path)
df.columns = df.columns.str.strip()

# Save hash of dataset
def hash_file_contents(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

dataset_hash = hash_file_contents(dataset_path)
with open('models/dataset_hash.txt', 'w') as f:
    f.write(dataset_hash)

# Drop ID column if present
if 'id' in df.columns:
    df.drop('id', axis=1, inplace=True)

# Separate features and target
X = df.drop('fault_severity', axis=1)
y = df['fault_severity']
X_raw = X.copy()  # For CatBoost

# Encode and scale for models that require numeric input
label_encoders = {}
for col in X.columns:
    if X[col].dtype == 'object':
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train_rf, X_test_rf, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
X_train_cb, X_test_cb, _, _ = train_test_split(X_raw, y, test_size=0.2, random_state=42)

# Train Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_rf, y_train)

# Train CatBoost
cat_features = [i for i, col in enumerate(X_raw.columns) if X_raw[col].dtype == 'object']
catboost_model = CatBoostClassifier(verbose=0, random_state=42)
catboost_model.fit(X_train_cb, y_train, cat_features=cat_features)

# Train XGBoost
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
xgb_model.fit(X_train_rf, y_train)

# Train LightGBM
lgbm_model = LGBMClassifier(random_state=42)
lgbm_model.fit(X_train_rf, y_train)

# Save all models
models = {
    "random_forest": rf_model,
    "catboost": catboost_model,
    "xgboost": xgb_model,
    "lightgbm": lgbm_model
}
with open("models/model.pkl", "wb") as f:
    pickle.dump(models, f)

# Save scaler and encoders
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("models/label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

# Evaluation and metrics
metrics = {}

def generate_confusion_matrix(y_true, y_pred, model_name, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def generate_severity_bar_plot(y_pred, model_name, filename):
    y_pred = np.array(y_pred).ravel()  
    plt.figure(figsize=(5, 3))
    sns.countplot(x=y_pred)
    plt.title(f"{model_name} - Severity Classification")
    plt.xlabel("Predicted Severity")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_pred = np.array(y_pred).ravel()  
    acc = accuracy_score(y_test, y_pred)
    metrics[name] = {
        "accuracy": acc,
        "report": classification_report(y_test, y_pred, output_dict=True)
    }
    display_name = name.replace("_", " ").title()
    generate_confusion_matrix(y_test, y_pred, display_name, f"static/confusion_matrix_{name}.png")
    generate_severity_bar_plot(y_pred, display_name, f"static/severity_distribution_{name}.png")
    print(f"✅ {display_name} Accuracy: {acc * 100:.2f}%")

# Run evaluations
evaluate_model(rf_model, X_test_rf, y_test, "random_forest")
evaluate_model(catboost_model, X_test_cb, y_test, "catboost")
evaluate_model(xgb_model, X_test_rf, y_test, "xgboost")
evaluate_model(lgbm_model, X_test_rf, y_test, "lightgbm")

# Save all reports
with open("models/classification_report.json", "w") as f:
    json.dump(metrics, f, indent=4)

# Generate model comparison bar chart
def plot_model_comparison(metrics, filename):
    names = list(metrics.keys())
    accuracies = [metrics[model]["accuracy"] for model in names]

    plt.figure(figsize=(7, 5))
    sns.barplot(x=names, y=accuracies, palette="viridis")
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.xlabel("Model")
    plt.title("Model Accuracy Comparison")
    for i, acc in enumerate(accuracies):
        plt.text(i, acc + 0.02, f"{acc*100:.2f}%", ha='center')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

# Save comparison chart
plot_model_comparison(metrics, "static/model_comparison_accuracy.png")

print("✅ All models, metrics, and plots saved successfully.")
