from flask import Flask, render_template, request, flash, redirect
import os
import numpy as np
from PIL import Image
from werkzeug.utils import secure_filename

# Torch imports
import torch
import torch.nn as nn
from torchvision import models

# Image processing
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ---------------------------------------------------
# 🔧 Flask App Config
# ---------------------------------------------------
app = Flask(__name__)
app.secret_key = "your-secret-key"
app.config["UPLOAD_FOLDER"] = "static/uploads/"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}

# ===========================================
# 🧭 Config
# ===========================================
MODEL_PATH = "stroke_classifier_attention.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 380
CLASS_NAMES = ["İnme Yok (Normal)", "İskemi (Ischemic Stroke)", "Kanama (Hemorrhagic Stroke)"]

# ===========================================
# 🧩 Model Architecture
# ===========================================
class AttentionFusion(nn.Module):
    def __init__(self, in_features, hidden_size=128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, features):
        attn_weights = self.attention(features)
        fused = torch.sum(features * attn_weights, dim=1)
        return fused

class StrokeClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.base_model = models.efficientnet_b0(weights="IMAGENET1K_V1")
        self.base_model.classifier = nn.Identity()
        self.fusion = AttentionFusion(in_features=1280)
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, x):
        features = self.base_model(x)
        features = features.unsqueeze(1)
        fused = self.fusion(features)
        out = self.classifier(fused)
        return out

# ===========================================
# ⚙️ Load Model
# ===========================================
stroke_model = StrokeClassifier(num_classes=3)
stroke_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
stroke_model.to(DEVICE)
stroke_model.eval()

print("✅ Model loaded and ready for prediction")

# ===========================================
# 🧩 Image Transform
# ===========================================
transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2(),
])

# ===========================================
# 📷 Prediction Function
# ===========================================
def predict_stroke(img_array):
    """
    Predict stroke classification from numpy array
    
    Args:
        img_array: numpy array of shape (H, W, 3) in RGB format
    
    Returns:
        tuple: (predicted_class_name, confidence_score)
    """
    try:
        # Convert RGB to grayscale then back to RGB (as in original training)
        if len(img_array.shape) == 3:
            img_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            img_gray = img_array
        
        img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
        
        # Apply transformations
        augmented = transform(image=img)
        img_tensor = augmented['image'].unsqueeze(0).to(DEVICE)

        # Model inference
        with torch.no_grad():
            outputs = stroke_model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred_class].item()

        return CLASS_NAMES[pred_class], confidence
    
    except Exception as e:
        print(f"Error in predict_stroke: {str(e)}")
        raise


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------
# 🌐 ROUTES
# ---------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")
models = {
    "efficientnet": {
        "name": "EfficientNet",
        "accuracy": 92
    },
    "vit": {
        "name": "Vision Transformer",
        "accuracy": 94
    },
    "tabtransformer": {
        "name": "TabTransformer",
        "accuracy": 89
    },
    "gnn": {
        "name": "Graph Neural Network",
        "accuracy": 90
    }
}

# -----------------------------------------------------
# MODEL PAGE ROUTE
# -----------------------------------------------------
@app.route('/model')
def model():
    selected_model = request.args.get('model', 'efficientnet')

    # fallback to default if key does not exist
    model_data = models.get(selected_model, models["efficientnet"])

    return render_template(
        "model.html",
        model=model_data,
        models=models,
        selected_model=selected_model
    )


from PIL import Image
import os

@app.route("/image_prediction", methods=["GET", "POST"])
def image_prediction():
    prediction = None
    confidence = None
    image_data = None   # this will store file path for HTML display
    image_data1 = None  # initialize image_data1 for the template

    if request.method == "POST":
        file = request.files.get("file")

        if not file or file.filename == "":
            flash("No file selected", "error")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Invalid file type. Please upload PNG, JPG, JPEG, or BMP", "error")
            return redirect(request.url)

        try:
            # -------------------------
            # 1️⃣ Save the uploaded image
            # -------------------------
            filename = secure_filename(file.filename)
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(save_path)

            # Save relative path for HTML
            image_data1 = f"/static/uploads/{filename}"

            # -------------------------
            # 2️⃣ Load saved image for prediction
            # -------------------------
            img_bgr = cv2.imread(save_path)

            if img_bgr is None:
                flash("Could not decode image. File may be corrupted.", "error")
                return redirect(request.url)

            # Convert BGR → RGB
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # -------------------------
            # 3️⃣ Prediction
            # -------------------------
            prediction, confidence = predict_stroke(img_rgb)

            flash("Image processed successfully!", "success")

        except Exception as e:
            print(f"Full error: {str(e)}")
            import traceback
            traceback.print_exc()
            flash(f"Error processing image: {str(e)}", "error")
            return redirect(request.url)

    return render_template("image_prediction.html",
                           prediction=prediction,
                           confidence=confidence * 100 if confidence else None,
                           image_data=image_data1)




import joblib
# Load the trained Random Forest model
model = joblib.load("random_forest_model.joblib")

# Column names matching training data
FEATURE_COLUMNS = [
    'age', 'hypertension', 'heart_disease', 'avg_glucose_level', 'bmi',
    'gender_Male', 'ever_married_Yes', 'work_type_Never_worked',
    'work_type_Private', 'work_type_Self-employed',
    'Residence_type_Urban',
    'smoking_status_formerly smoked', 'smoking_status_never smoked', 'smoking_status_smokes'
]
import pandas as pd
@app.route("/data_prediction", methods=["GET", "POST"])
def data_prediction():
    prediction = None
    confidence = None
    risk_factors = []

    if request.method == "POST":
        try:
            # --- Collect numeric inputs ---
            age = float(request.form.get("age"))
            hypertension = int(request.form.get("hypertension"))
            heart_disease = int(request.form.get("heart_disease"))
            avg_glucose_level = float(request.form.get("avg_glucose_level"))
            bmi = float(request.form.get("bmi"))

            # --- Collect categorical inputs ---
            gender = request.form.get("gender")              # Male/Female
            ever_married = request.form.get("ever_married")  # Yes/No
            work_type = request.form.get("work_type")        # Never_worked / Private / Self-employed
            residence = request.form.get("Residence_type")   # Urban / Rural
            smoking_status = request.form.get("smoking_status")  # never / former / current

            # --- One-hot encoding ---
            gender_Male = 1 if gender == "Male" else 0
            ever_married_Yes = 1 if ever_married == "Yes" else 0

            work_type_Never_worked = 1 if work_type == "Never_worked" else 0
            work_type_Private = 1 if work_type == "Private" else 0
            work_type_Self_employed = 1 if work_type == "Self-employed" else 0

            Residence_type_Urban = 1 if residence == "Urban" else 0

            smoking_status_formerly_smoked = 1 if smoking_status == "former" else 0
            smoking_status_never_smoked = 1 if smoking_status == "never" else 0
            smoking_status_smokes = 1 if smoking_status == "current" else 0

            # --- Prepare input data in correct order ---
            input_data = [
                age,
                hypertension,
                heart_disease,
                avg_glucose_level,
                bmi,
                gender_Male,
                ever_married_Yes,
                work_type_Never_worked,
                work_type_Private,
                work_type_Self_employed,
                Residence_type_Urban,
                smoking_status_formerly_smoked,
                smoking_status_never_smoked,
                smoking_status_smokes
            ]

            # --- Convert to DataFrame (prevents feature name warning) ---
            input_df = pd.DataFrame([input_data], columns=FEATURE_COLUMNS)

            # --- Make prediction ---
            pred_label = model.predict(input_df)[0]
            pred_proba = model.predict_proba(input_df)[0][1]  # probability of stroke=1
            print(input_df)
            print(f"Predicted Label: {pred_label}, Probability: {pred_proba}========================")
            # --- Format output ---
            prediction = "High Risk of Stroke" if pred_label == 1 else "Low Risk of Stroke"
            confidence = round(pred_proba * 100, 2)

            # --- Determine simple risk factors ---
            if hypertension == 1:
                risk_factors.append("Hypertension")
            if heart_disease == 1:
                risk_factors.append("Heart Disease")
            if bmi > 30:
                risk_factors.append("High BMI")
            if avg_glucose_level > 140:
                risk_factors.append("High Glucose Level")
            if smoking_status != "never":
                risk_factors.append("Smoking")
            if age > 60:
                risk_factors.append("Older Age")

            flash("Data processed successfully", "success")

        except Exception as e:
            flash(f"Error processing data: {str(e)}", "error")

    return render_template(
        "data_prediction.html",
        prediction=prediction,
        confidence=confidence,
        risk_factors=risk_factors
    )



# ---------------------------------------------------
# 🚀 Run App
# ---------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
