
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import io
import base64
import os
import tempfile
from fpdf import FPDF
from datetime import datetime

app = FastAPI(title="Heart Disease Risk Prediction")

# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
model = None
scaler = None

# Fallback statistics (UCI Heart Dataset estimated means/stds)
FALLBACK_MEANS = np.array([54.4, 131.6, 246.3, 149.6, 1.04])
FALLBACK_STDS = np.array([9.08, 17.5, 51.8, 22.9, 1.16])

class HeartData(BaseModel):
    age: float
    trestbps: float
    chol: float
    thalch: float
    oldpeak: float
    sex: str
    cp: str
    fbs: bool
    restecg: str
    exang: bool
    slope: str

class ReportRequest(BaseModel):
    data: HeartData
    risk_percentage: float
    shap_image: str  # Base64 string

@app.on_event("startup")
def load_artifacts():
    global model, scaler
    try:
        model = joblib.load('random_forest_model.joblib')
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Failed to load model: {e}")
    
    try:
        scaler = joblib.load('scaler.joblib')
        print("Scaler loaded successfully.")
    except:
        print("Scaler not found. Using fallback UCI Heart Disease statistics.")
        scaler = None

def preprocess_input(data: HeartData) -> pd.DataFrame:
    # 1. Prepare numericals
    numericals = np.array([
        data.age, data.trestbps, data.chol, data.thalch, data.oldpeak
    ])
    
    # Scale numericals
    if scaler:
        scaled_nums = scaler.transform([numericals])[0]
    else:
        # Manual standardization: (x - mean) / std
        scaled_nums = (numericals - FALLBACK_MEANS) / FALLBACK_STDS

    # 2. Prepare categoricals
    cats = {
        'sex_Female': 0, 'sex_Male': 0,
        'cp_asymptomatic': 0, 'cp_atypical angina': 0, 'cp_non-anginal': 0, 'cp_typical angina': 0,
        'fbs_False': 0, 'fbs_True': 0,
        'restecg_lv hypertrophy': 0, 'restecg_normal': 0, 'restecg_st-t abnormality': 0,
        'exang_False': 0, 'exang_True': 0,
        'slope_downsloping': 0, 'slope_flat': 0, 'slope_upsloping': 0
    }

    if data.sex == "Female": cats['sex_Female'] = 1
    else: cats['sex_Male'] = 1
    
    cp_map = {
        "Typical Angina": 'cp_typical angina', "Atypical Angina": 'cp_atypical angina',
        "Non-anginal": 'cp_non-anginal', "Asymptomatic": 'cp_asymptomatic'
    }
    if data.cp in cp_map: cats[cp_map[data.cp]] = 1
    
    if data.fbs: cats['fbs_True'] = 1
    else: cats['fbs_False'] = 1
    
    ecg_map = {"Normal": 'restecg_normal', "ST-T Abnormality": 'restecg_st-t abnormality', "LV Hypertrophy": 'restecg_lv hypertrophy'}
    if data.restecg in ecg_map: cats[ecg_map[data.restecg]] = 1
    
    if data.exang: cats['exang_True'] = 1
    else: cats['exang_False'] = 1
    
    slope_map = {"Upsloping": 'slope_upsloping', "Flat": 'slope_flat', "Downsloping": 'slope_downsloping'}
    if data.slope in slope_map: cats[slope_map[data.slope]] = 1
    
    final_vector = [
        scaled_nums[0], scaled_nums[1], scaled_nums[2], scaled_nums[3], scaled_nums[4],
        cats['sex_Female'], cats['sex_Male'],
        cats['cp_asymptomatic'], cats['cp_atypical angina'], cats['cp_non-anginal'], cats['cp_typical angina'],
        cats['fbs_False'], cats['fbs_True'],
        cats['restecg_lv hypertrophy'], cats['restecg_normal'], cats['restecg_st-t abnormality'],
        cats['exang_False'], cats['exang_True'],
        cats['slope_downsloping'], cats['slope_flat'], cats['slope_upsloping']
    ]
    
    columns = [
        'age', 'trestbps', 'chol', 'thalch', 'oldpeak',
        'sex_Female', 'sex_Male',
        'cp_asymptomatic', 'cp_atypical angina', 'cp_non-anginal', 'cp_typical angina',
        'fbs_False', 'fbs_True',
        'restecg_lv hypertrophy', 'restecg_normal', 'restecg_st-t abnormality',
        'exang_False', 'exang_True',
        'slope_downsloping', 'slope_flat', 'slope_upsloping'
    ]
    
    return pd.DataFrame([final_vector], columns=columns)

@app.post("/predict")
async def predict(data: HeartData):
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded")

    df_input = preprocess_input(data)
    risk_prob = model.predict_proba(df_input)[0][1]
    
    explainer = shap.Explainer(model)
    shap_values = explainer(df_input)
    
    shap_values_class1 = shap_values[:, :, 1]
    
    feature_names_display = {
        'age': 'Age', 'trestbps': 'Resting BP', 'chol': 'Cholesterol', 
        'thalch': 'Max Heart Rate', 'oldpeak': 'Oldpeak (ST)',
        'sex_Female': 'Sex: Female', 'sex_Male': 'Sex: Male',
        'cp_asymptomatic': 'CP: Asymptomatic', 'cp_atypical angina': 'CP: Atypical',
        'cp_non-anginal': 'CP: Non-anginal', 'cp_typical angina': 'CP: Typical',
        'fbs_False': 'Fasting Sugar < 120', 'fbs_True': 'Fasting Sugar > 120',
        'restecg_lv hypertrophy': 'ECG: LV Hypertrophy', 'restecg_normal': 'ECG: Normal',
        'restecg_st-t abnormality': 'ECG: St-T Abn',
        'exang_False': 'Exercise Angina: No', 'exang_True': 'Exercise Angina: Yes',
        'slope_downsloping': 'Slope: Down', 'slope_flat': 'Slope: Flat', 'slope_upsloping': 'Slope: Up'
    }
    
    new_names = [feature_names_display.get(col, col) for col in df_input.columns]
    shap_values_class1.feature_names = new_names
    
    plt.figure()
    shap.plots.waterfall(shap_values_class1[0], show=False, max_display=10)
    
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches='tight')
    plt.close()
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
    
    return {
        "risk_percentage": round(risk_prob * 100, 2),
        "shap_image": f"data:image/png;base64,{img_b64}"
    }

class PDF(FPDF):
    def header(self):
        # Logo or Title
        self.set_font('Helvetica', 'B', 20)
        self.set_text_color(26, 58, 92) # Dark Blue
        self.cell(0, 10, 'Cardiovascular Risk Report', 0, 1, 'C')
        self.ln(5)
        # Line break
        self.set_draw_color(230, 57, 70) # Red
        self.set_line_width(1)
        self.line(10, 25, 200, 25)
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(128)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}} | Generated by AI Support System', 0, 0, 'C')

@app.post("/generate_report")
async def generate_report(req: ReportRequest):
    pdf = PDF()
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Date
    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(100)
    pdf.cell(0, 10, f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True, align='R')
    pdf.ln(5)

    # Patient Data Section
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(0)
    pdf.card_data = req.data.dict()
    
    pdf.set_fill_color(240, 240, 240)
    pdf.cell(0, 10, " Patient Clinical Data", 0, 1, 'L', fill=True)
    pdf.ln(5)
    
    pdf.set_font("Helvetica", size=11)
    
    # Table layout
    col_width = 95
    line_height = 8
    
    keys = list(pdf.card_data.keys())
    for i in range(0, len(keys), 2):
        key1 = keys[i]
        val1 = pdf.card_data[key1]
        
        # Cell 1
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(40, line_height, f"{key1.capitalize()}:", border=1)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(55, line_height, f"{val1}", border=1)
        
        # Cell 2
        if i + 1 < len(keys):
            key2 = keys[i+1]
            val2 = pdf.card_data[key2]
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(40, line_height, f"{key2.capitalize()}:", border=1)
            pdf.set_font("Helvetica", "", 10)
            pdf.cell(55, line_height, f"{val2}", border=1)
        pdf.ln(line_height)
    
    pdf.ln(10)

    # Risk Score Section
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_fill_color(240, 240, 240)
    pdf.cell(0, 10, " Risk Assessment", 0, 1, 'L', fill=True)
    pdf.ln(5)
    
    risk = req.risk_percentage
    category = "Low Risk"
    color = (0, 150, 0) # Green
    if risk >= 20 and risk < 60:
        category = "Moderate Risk"
        color = (255, 140, 0) # Orange
    elif risk >= 60:
        category = "High Risk"
        color = (220, 20, 60) # Red
        
    pdf.set_font("Helvetica", size=12)
    pdf.cell(40, 10, "Estimated Risk:", 0, 0)
    
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(*color)
    pdf.cell(30, 10, f"{risk}%", 0, 0)
    
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, f"({category})", 0, 1)
    pdf.set_text_color(0)
    pdf.ln(5)
    
    pdf.set_font("Helvetica", "I", 10)
    pdf.multi_cell(0, 5, "Note: This is an AI-generated estimate based on statistical models. It is not a medical diagnosis. Please consult a cardiologist for verification.")
    pdf.ln(10)

    # SHAP Image
    if req.shap_image:
        pdf.set_font("Helvetica", "B", 14)
        pdf.set_fill_color(240, 240, 240)
        pdf.cell(0, 10, " Factor Analysis (SHAP)", 0, 1, 'L', fill=True)
        pdf.ln(5)
        
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5, "The chart below shows how each feature contributed to the risk prediction. Red bars indicate factors increasing risk, while blue bars indicate factors reducing risk.")
        pdf.ln(5)
        
        try:
            # Decode image
            head, context = req.shap_image.split(',')
            img_data = base64.b64decode(context)
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                tmp.write(img_data)
                tmp_path = tmp.name
            
            # Embed image
            # Width = 170mm to fill width
            pdf.image(tmp_path, x=20, w=170)
            
            os.remove(tmp_path)
        except Exception as e:
            pdf.cell(0, 10, f"Error rendering image: {str(e)}", ln=True)

    # Output
    out_file = "report.pdf"
    pdf.output(out_file)
    
    return FileResponse(out_file, media_type="application/pdf", filename="cardio_risk_report.pdf")

app.mount("/", StaticFiles(directory="static", html=True), name="static")
