import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import medmnist
from medmnist import INFO
import numpy as np
import pandas as pd
import cv2
from fpdf import FPDF
import datetime

st.set_page_config(page_title="Cancer Diagnostic AI", page_icon="🔬", layout="centered")

# --- CUSTOM CSS ---
st.markdown("""
<style>
/* Base Theme & Glassmorphism */
.stApp {
    background-color: #f0f4f8;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
.glass-panel {
    background: rgba(255, 255, 255, 0.65);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.4);
    box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.05);
    padding: 1.5rem;
    margin-bottom: 2rem;
}

/* Alert Animations */
@keyframes pulse-red {
    0% { box-shadow: 0 0 10px rgba(255, 75, 75, 0.4); }
    50% { box-shadow: 0 0 20px rgba(255, 75, 75, 0.7); }
    100% { box-shadow: 0 0 10px rgba(255, 75, 75, 0.4); }
}
@keyframes pulse-yellow {
    0% { box-shadow: 0 0 10px rgba(255, 193, 7, 0.4); }
    50% { box-shadow: 0 0 20px rgba(255, 193, 7, 0.7); }
    100% { box-shadow: 0 0 10px rgba(255, 193, 7, 0.4); }
}
@keyframes pulse-green {
    0% { box-shadow: 0 0 10px rgba(40, 167, 69, 0.4); }
    50% { box-shadow: 0 0 20px rgba(40, 167, 69, 0.7); }
    100% { box-shadow: 0 0 10px rgba(40, 167, 69, 0.4); }
}

.alert-card {
    border-radius: 8px;
    padding: 1rem 1.5rem;
    margin: 1rem 0;
    color: #333;
    font-weight: 500;
}
.alert-high {
    background: linear-gradient(135deg, rgba(255,75,75,0.15), rgba(255,75,75,0.05));
    border-left: 6px solid #ff4b4b;
    animation: pulse-red 2s infinite;
}
.alert-mod {
    background: linear-gradient(135deg, rgba(255,193,7,0.15), rgba(255,193,7,0.05));
    border-left: 6px solid #ffc107;
    animation: pulse-yellow 2s infinite;
}
.alert-low {
    background: linear-gradient(135deg, rgba(40,167,69,0.15), rgba(40,167,69,0.05));
    border-left: 6px solid #28a745;
    animation: pulse-green 2s infinite;
}

.section-title {
    color: #2c3e50;
    font-weight: 700;
    margin-bottom: 1rem;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# --- MODEL & UTILS ---
data_flag = 'pathmnist'
info = INFO[data_flag]
labels = info['label']

class SimpleCNN(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

@st.cache_resource
def load_model():
    n_classes = len(labels)
    n_channels = info['n_channels']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleCNN(n_channels, n_classes)
    
    try:
        model.load_state_dict(torch.load('pathmnist_simplecnn.pth', map_location=device, weights_only=True))
        model.eval()
        model = model.to(device)
        return model, device
    except Exception as e:
        return None, None

model, device = load_model()

data_transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[.5] * info['n_channels'], std=[.5] * info['n_channels'])
])

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
        
    def save_activation(self, module, input, output):
        self.activations = output
        
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def __call__(self, x, class_idx=None):
        self.model.eval()
        output = self.model(x)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
            
        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward(retain_graph=True)
        
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(self.activations * weights, dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam.detach().cpu().numpy()[0, 0]
        
        cam = cam - np.min(cam)
        if np.max(cam) != 0:
            cam = cam / np.max(cam)
        return cam

def generate_medical_report(patient_age, tumor_size, biomarker, results, report_path="medical_report.pdf"):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    
    pdf.cell(190, 10, txt="Medical AI Diagnostic Report", ln=True, align='C')
    pdf.set_font("Arial", '', 10)
    pdf.cell(190, 10, txt=f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align='C')
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(190, 10, txt="Patient Clinical Profile", ln=True, border='B')
    pdf.set_font("Arial", '', 11)
    pdf.cell(190, 8, txt=f"Age: {patient_age} years", ln=True)
    pdf.cell(190, 8, txt=f"Tumor Size: {tumor_size} cm", ln=True)
    pdf.cell(190, 8, txt=f"Biomarker Status: {biomarker}", ln=True)
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(190, 10, txt="AI Diagnostic Results", ln=True, border='B')
    for i, res in enumerate(results):
        pdf.set_font("Arial", 'B', 11)
        pdf.cell(190, 8, txt=f"Sample {i+1}: {res['filename']}", ln=True)
        pdf.set_font("Arial", '', 11)
        pdf.cell(190, 8, txt=f"Prediction: {res['predicted_label']} (Confidence: {res['confidence']:.2f}%)", ln=True)
        pdf.cell(190, 8, txt=f"Medical Risk Score: {res['risk_score']:.1f}/100 -> {res['risk_level']}", ln=True)
        
        safe_msg = res['alert_msg'].encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 8, txt=f"Insight: {safe_msg}")
        pdf.ln(3)
        
    pdf.ln(10)
    pdf.set_font("Arial", 'I', 9)
    pdf.multi_cell(0, 5, txt="Disclaimer: This is an AI-generated clinical assistance report. It is NOT a definitive medical diagnosis and should be reviewed by a certified healthcare professional.", align='C')
    
    pdf.output(report_path)
    return report_path

def calculate_risk(age, size, biomarker, predicted_label, confidence):
    score = 0
    if age > 60: score += 15
    elif age > 40: score += 10
        
    if size > 5.0: score += 30
    elif size > 2.0: score += 15
        
    if biomarker == 'Positive (High Risk)': score += 25
    elif biomarker == 'Equivocal (Warning)': score += 10
        
    high_risk_classes = ['Colorectal Adenocarcinoma Epithelium', 'Cancer-Associated Stroma']
    mod_risk_classes = ['Mucus', 'Lymphocytes', 'Debris']
    
    if predicted_label in high_risk_classes:
        score += 30 * (confidence / 100)
    elif predicted_label in mod_risk_classes:
        score += 10 * (confidence / 100)
        
    if score > 70:
        return "High Risk", score, "URGENT: High probability of malignant tissue. Immediate oncology review recommended."
    elif score >= 40:
        return "Moderate Risk", score, "WARNING: Suspicious markers detected. Further clinical testing advised."
    else:
        return "Low Risk", score, "SAFE: Minimal risk indicators. Maintain routine follow-up."

# --- MAIN APP ---
st.title("🔬 Automated cancer Tissue classifier")
st.markdown("Automated tissue classification and multi-modal risk scoring platform.")

if model is None:
    st.error("Model file `pathmnist_simplecnn.pth` not found. Please train the model first.")
    st.stop()

# PATIENT INPUTS (Sidebar)
with st.sidebar:
    st.header("📋 Patient Clinical Profile")
    st.markdown("Enter patient metrics for combined risk assessment:")
    patient_age = st.number_input("Patient Age", min_value=1, max_value=120, value=55)
    tumor_size = st.number_input("Tumor Size / Margin (cm)", min_value=0.0, max_value=20.0, value=2.5, step=0.5)
    biomarker = st.selectbox("Blood Biomarker Status", ["Negative (Low Risk)", "Equivocal (Warning)", "Positive (High Risk)"])
    
    st.markdown("---")
    st.header("Dataset Classes")
    for k, v in labels.items():
        st.text(f"{k}: {v.title()}")

# 1. IMAGE UPLOAD SECTION
st.markdown("<h3 class='section-title'>1. Image Upload</h3>", unsafe_allow_html=True)
uploaded_files = st.file_uploader("Upload Histopathological Image Patches (JPEG/PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if uploaded_files:
    results = []
    
    # 2. PREDICTION & SMART ALERTS
    st.markdown("<h3 class='section-title'>2. Prediction & Smart Alerts</h3>", unsafe_allow_html=True)
    
    for file in uploaded_files:
        file.seek(0)
        image = Image.open(file).convert('RGB')
        input_tensor = data_transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted_idx = torch.max(probs, 0)
            
        pred_label = labels[str(predicted_idx.item())].title()
        conf_score = confidence.item() * 100
        
        r_level, r_score, alert_msg = calculate_risk(patient_age, tumor_size, biomarker, pred_label, conf_score)
        
        results.append({
            'filename': file.name,
            'image': image,
            'input_tensor': input_tensor,
            'predicted_label': pred_label,
            'confidence': conf_score,
            'risk_level': r_level,
            'risk_score': r_score,
            'alert_msg': alert_msg,
            'probabilities': probs.cpu().numpy()
        })
        
        st.markdown(f"**Sample:** `{file.name}`")
        st.image(image, width=150)
        
        if r_level == "High Risk":
            alert_class = "alert-high"
            icon = "🔴"
        elif r_level == "Moderate Risk":
            alert_class = "alert-mod"
            icon = "🟡"
        else:
            alert_class = "alert-low"
            icon = "🟢"
            
        st.markdown(f"""
        <div class="alert-card {alert_class}">
            <div style="font-size: 1.1rem; margin-bottom: 5px;">{icon} <b>{r_level}</b> - Score: {r_score:.1f}/100</div>
            <div style="font-size: 0.95rem;"><b>AI Diagnosis:</b> {pred_label} ({conf_score:.1f}% confidence)</div>
            <div style="font-size: 0.9rem; margin-top: 5px; opacity: 0.9;"><i>{alert_msg}</i></div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")

    # 3. HEATMAP VISUALIZATION
    st.markdown("<h3 class='section-title'>3. AI Attention Map (Grad-CAM)</h3>", unsafe_allow_html=True)
    st.write("Visualizing regions driving the neural network's predictions.")
    
    target_layer = model.features[4]
    cam_extractor = GradCAM(model, target_layer)
    
    for res in results:
        cam = cam_extractor(res['input_tensor'])
        img_np = np.array(res['image'])
        cam_resized = cv2.resize(cam, (img_np.shape[1], img_np.shape[0]))
        
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(img_np, 0.5, heatmap, 0.5, 0)
        
        st.markdown(f"**Focus Regions for:** `{res['filename']}` ({res['predicted_label']})")
        st.image(overlay, width=250, caption="Heatmap Overlay")
        st.markdown("<br>", unsafe_allow_html=True)

    # 4. COMPARISON & ANALYTICS
    st.markdown("<h3 class='section-title'>4. Comparison & Analytics</h3>", unsafe_allow_html=True)
    
    if len(results) > 1:
        st.subheader("Multi-Sample Risk Assessment")
        
        df_comp = pd.DataFrame([{
            'Sample': r['filename'],
            'Tissue Prediction': r['predicted_label'],
            'Confidence (%)': round(r['confidence'], 1),
            'Risk Score': round(r['risk_score'], 1),
            'Risk Level': r['risk_level']
        } for r in results])
        st.dataframe(df_comp, use_container_width=True)
        
        st.bar_chart(df_comp.set_index('Sample')['Risk Score'])
        
        high_r = max(results, key=lambda x: x['risk_score'])
        st.warning(f"⚠️ **Highest Risk Prioritized:** `{high_r['filename']}` requires primary attention with a score of {high_r['risk_score']:.1f}.")
        
    else:
        st.subheader("Class Probability Distribution")
        prob_df = pd.DataFrame({
            'Tissue Type': [labels[str(i)].title() for i in range(len(labels))],
            'Probability (%)': results[0]['probabilities'] * 100
        }).sort_values(by='Probability (%)', ascending=False)
        st.bar_chart(prob_df.set_index('Tissue Type'))

    # PDF REPORT DOWNLOAD
    st.markdown("<h3 class='section-title'>Export</h3>", unsafe_allow_html=True)
    report_path = generate_medical_report(patient_age, tumor_size, biomarker, results)
    
    with open(report_path, "rb") as f:
        st.download_button(
            label="📄 Download Medical Report (PDF)",
            data=f,
            file_name=f"Medical_Report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf"
        )
