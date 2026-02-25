from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
import pickle
import os
import hashlib
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
STATIC_FOLDER = 'static'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load models and preprocessing objects
with open('models/model.pkl', 'rb') as f:
    models = pickle.load(f)

with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('models/label_encoders.pkl', 'rb') as f:
    label_encoders = pickle.load(f)

with open('models/dataset_hash.txt', 'r') as f:
    trained_dataset_hash = f.read().strip()

expected_features = ['id', 'location', 'event_type', 'log_feature', 'volume', 'resource_type', 'severity_type']

def compute_file_hash(file_storage):
    file_storage.seek(0)
    file_bytes = file_storage.read()
    file_storage.seek(0)
    return hashlib.md5(file_bytes).hexdigest()

def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[0,1,2], yticklabels=[0,1,2])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {model_name}")
    path = os.path.join(STATIC_FOLDER, f"confusion_matrix_{model_name}.png")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def plot_severity_distribution(y_pred, model_name):
    y_pred = np.array(y_pred).ravel()
    plt.figure(figsize=(5, 3))
    sns.countplot(x=y_pred)
    plt.xlabel("Predicted Severity")
    plt.ylabel("Count")
    plt.title(f"Severity Classification - {model_name}")
    path = os.path.join(STATIC_FOLDER, f"severity_distribution_{model_name}.png")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

# ✅ Serve login page at root and also define 'login' route name for url_for
@app.route('/')
@app.route('/login', endpoint='login')
def login():
    return render_template('login.html')

@app.route('/home')
def home():
    return render_template('home.html')

@app.route('/upload')
def upload():
    return render_template('upload.html')

@app.route('/prediction')
def prediction():
    return render_template('prediction.html')

@app.route("/dashboard")
def metrics_dashboard():
    try:
        with open("models/classification_report.json", "r") as f:
            metrics = json.load(f)

        # Check if the comparison image exists
        comparison_image_filename = "model_comparison_accuracy.png"
        comparison_image_path = os.path.join(STATIC_FOLDER, comparison_image_filename)
        comparison_image = None
        if os.path.exists(comparison_image_path):
            comparison_image = comparison_image_filename

        return render_template("dashboard.html", metrics=metrics, comparison_image=comparison_image)

    except Exception as e:
        print("Dashboard error:", e)
        return render_template("dashboard.html", metrics=None, comparison_image=None, error=str(e))

@app.route("/about")
def about():
    return render_template("about.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files.get('dataset')
        model_choice = request.form.get('model')

        if not file or model_choice not in models:
            return render_template('upload.html', predictions=None, accuracy=None, report=None, error='Invalid file or model selection.', model_choice=None, table_data=None)

        uploaded_hash = compute_file_hash(file)
        df = pd.read_csv(file)
        df.columns = df.columns.str.strip()

        missing = [col for col in expected_features if col not in df.columns]
        if missing:
            return render_template('upload.html', predictions=None, accuracy=None, report=None, error=f'Missing features: {missing}', model_choice=None, table_data=None)

        ids = df['id'].tolist()
        y_true = df['fault_severity'].values if 'fault_severity' in df.columns else None

        df_model_input = df.drop(columns=['id', 'fault_severity'], errors='ignore')
        model = models[model_choice]

        if model_choice == "catboost":
            y_pred = model.predict(df_model_input)

        elif model_choice in ["xgboost", "random_forest", "lightgbm"]:
            for col in df_model_input.columns:
                if col in label_encoders:
                    df_model_input[col] = label_encoders[col].transform(df_model_input[col].astype(str))
            df_scaled = scaler.transform(df_model_input)
            y_pred = model.predict(df_scaled)

        else:
            return render_template('upload.html', predictions=None, accuracy=None, report=None, error='Unsupported model.', model_choice=None, table_data=None)

        y_pred = np.array(y_pred).flatten()
        df_display = df.copy()
        df_display['prediction'] = y_pred
        table_data = df_display.to_dict(orient='records')

        predictions = [{"id": ids[i], "prediction": int(y_pred[i])} for i in range(min(5, len(y_pred)))]

        accuracy = None
        report = None
        confusion_image = None
        severity_image = None

        if uploaded_hash == trained_dataset_hash:
            with open('models/classification_report.json', 'r') as f:
                metrics = json.load(f)
            model_metrics = metrics.get(model_choice)
            if model_metrics:
                accuracy = model_metrics.get("accuracy")
                report = model_metrics.get("report")
                confusion_image = f"confusion_matrix_{model_choice}.png"
                severity_image = f"severity_distribution_{model_choice}.png"
        elif y_true is not None:
            accuracy = round(accuracy_score(y_true, y_pred), 4)
            report = classification_report(y_true, y_pred, output_dict=True)
            plot_confusion_matrix(y_true, y_pred, model_choice)
            plot_severity_distribution(y_pred, model_choice)
            confusion_image = f"confusion_matrix_{model_choice}.png"
            severity_image = f"severity_distribution_{model_choice}.png"

        return render_template('upload.html',
                               predictions=predictions,
                               accuracy=accuracy,
                               report=report,
                               model_choice=model_choice,
                               error=None,
                               confusion_image=confusion_image,
                               severity_image=severity_image,
                               table_data=table_data)

    except Exception as e:
        return render_template('upload.html', predictions=None, accuracy=None, report=None, error=str(e), model_choice=None, table_data=None)

if __name__ == '__main__':
    app.run(debug=True)
