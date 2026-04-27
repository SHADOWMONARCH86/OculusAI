<div align="center">

<img src="https://img.shields.io/badge/OculusAI-Retinal%20Disease%20Detection-0ea5e9?style=for-the-badge&logo=eye&logoColor=white" alt="OculusAI"/>

# 👁 OculusAI
### AI-Powered Retinal Disease Detection System

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=flat-square&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-1.32-FF4B4B?style=flat-square&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-4.9-5C3EE8?style=flat-square&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-22c55e?style=flat-square"/>
</p>

<p>
  <img src="https://img.shields.io/badge/Accuracy-79%25-0ea5e9?style=flat-square"/>
  <img src="https://img.shields.io/badge/Classes-4-7c3aed?style=flat-square"/>
  <img src="https://img.shields.io/badge/Model-EfficientNetB3-f59e0b?style=flat-square"/>
</p>

> A full-stack deep learning system that classifies retinal fundus images into four diagnostic categories using transfer learning, test-time augmentation, and domain-specific computer vision heuristics.

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Demo](#-demo)
- [Architecture](#-architecture)
- [Model Performance](#-model-performance)
- [Project Structure](#-project-structure)
- [Setup & Installation](#-setup--installation)
- [Usage](#-usage)
- [Technical Details](#-technical-details)
- [Dataset](#-dataset)
- [Model Weights](#-model-weights)
- [Disclaimer](#-disclaimer)

---

## 🔬 Overview

OculusAI is an end-to-end retinal disease screening tool built to classify fundus photographs into four categories:

| Class | Description |
|---|---|
| 🩸 **Diabetic Retinopathy** | Microaneurysms and haemorrhages caused by diabetes-related vascular damage |
| 👁 **Glaucoma** | Optic nerve damage linked to elevated intraocular pressure |
| 🌫️ **Cataract** | Lens opacification causing blurred or dim vision |
| ✅ **Normal** | No significant retinal pathology detected |

The system combines a fine-tuned **EfficientNetB3** CNN with three domain-specific OpenCV heuristics (blur analysis, dark-spot detection, optic disc analysis) to produce robust predictions on real-world fundus images.

---

## ✨ Features

- 🧠 **Transfer Learning** — EfficientNetB3 pre-trained on ImageNet, fine-tuned on retinal data
- 🔁 **Test-Time Augmentation (TTA)** — 8-pass inference averaging for improved real-world accuracy
- 💡 **Ben Graham Preprocessing** — Illumination normalisation to handle varying fundus cameras
- 🔍 **CV Heuristic Signals** — Blur, dark-spot, and optic disc analysis as explainability aids
- ⚖️ **Focal Loss + Class Weights** — Addresses Glaucoma's low recall in fine-tuning phase
- 🔐 **User Authentication** — Secure login/register with hashed passwords (werkzeug)
- 📊 **Prediction History** — Per-user scan history with disease distribution chart
- 🖼️ **Annotated Output** — Highlighted region-of-interest overlay per predicted class
- 🌑 **Dark Medical UI** — Custom Streamlit theme built for clinical readability

---

## 🎬 Demo

```
streamlit run app.py
```

> Upload a retinal fundus image → get an AI prediction with confidence score,
> annotated image, class probability breakdown, and heuristic signal summary.

---

## 🏗 Architecture

```
Input Image (fundus photograph)
        │
        ▼
┌─────────────────────────┐
│   Ben Graham Preprocess │  ← Removes illumination gradients
│   + EfficientNet Scaling│  ← Canonical [-1, 1] normalisation
└─────────────────────────┘
        │
        ├──────────────────────────────────┐
        ▼                                  ▼
┌──────────────────┐            ┌─────────────────────┐
│  CNN Inference   │            │   CV Heuristics      │
│  EfficientNetB3  │            │  • Blur (Cataract)   │
│  + TTA (8-pass)  │            │  • Dark spots (DR)   │
│  → softmax probs │            │  • Disc mean (Glau.) │
└──────────────────┘            └─────────────────────┘
        │                                  │
        └──────────────┬───────────────────┘
                       ▼
            ┌─────────────────────┐
            │  Dynamic Ensemble   │
            │  CNN confidence     │
            │  threshold (0.60)   │
            │  + heuristic votes  │
            └─────────────────────┘
                       │
                       ▼
              Final Prediction
          (class + confidence score)
```

---

## 📈 Model Performance

Evaluated on 844 validation images (20% holdout, unseen during training):

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Cataract | 0.82 | 0.93 | 0.87 | 199 |
| Diabetic Retinopathy | 0.87 | 0.86 | 0.86 | 215 |
| Glaucoma | 0.96 | 0.50 | 0.66 | 211 |
| Normal | 0.65 | 0.88 | 0.75 | 219 |
| **Overall Accuracy** | | | **0.79** | **844** |

> **Note:** Glaucoma recall is a known challenge — fundus-based Glaucoma detection requires subtle cup-to-disc ratio analysis that is difficult to capture at 224×224. The retrained model with focal loss and class weights improves this further.

---

## 📁 Project Structure

```
OculusAI/
│
├── app.py                        # Streamlit web application
├── requirements.txt              # Python dependencies
├── .gitignore
├── README.md
│
├── training_Scripts/
│   └── retinal_model.py          # EfficientNetB3 training script
│
├── models/                       # Model weights (see download link below)
│   ├── retinal_model.keras       # ← download separately
│   └── class_indices.npy         # ← download separately
│
├── datasets/                     # Not included (see Dataset section)
│   └── retinal_dataset/
│       ├── cataract/
│       ├── diabetic_retinopathy/
│       ├── glaucoma/
│       └── normal/
│
└── uploads/                      # Auto-created at runtime
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.11 (recommended) or 3.12
- pip
- Git

### 1. Clone the repository

```bash
git clone https://github.com/SHADOWMONARCH86/OculusAI.git
cd OculusAI
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download model weights

Download `retinal_model.keras` and `class_indices.npy` from the link below and place them in the `models/` folder:

> 📦 **[Download Model Weights — Hugging Face](https://huggingface.co/zenjay07/retinal_model/resolve/main/retinal_model.keras)**

```
models/
├── retinal_model.keras
└── class_indices.npy
```

### 5. Run the app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## 🚀 Usage

1. **Register** an account using the sidebar
2. **Login** with your credentials
3. **Upload** a retinal fundus image (JPEG or PNG, max 5MB)
4. Click **Run Analysis**
5. View:
   - Predicted disease class + confidence score
   - Annotated image with highlighted region of interest
   - Class probability breakdown for all 4 categories
   - CV heuristic signal summary
6. Check **History** tab for past predictions and disease distribution

---

## 🔧 Technical Details

### Model Training

| Parameter | Value |
|---|---|
| Base Model | EfficientNetB3 (ImageNet weights) |
| Input Size | 224 × 224 × 3 |
| Phase 1 | Head training, base frozen, LR = 1e-3 |
| Phase 2 | Fine-tune last 50 layers, focal loss, LR = 1e-5 |
| Augmentation | Flip, rotation ±15°, zoom ±10%, brightness ±12%, contrast ±15% |
| Preprocessing | Ben Graham illumination normalisation + EfficientNet preprocess_input |
| Loss (Phase 1) | Sparse categorical cross-entropy + balanced class weights |
| Loss (Phase 2) | Focal loss (γ=2, α=0.25) + balanced class weights |
| Glaucoma fix | 2× oversampling + higher class weight + focal loss |

### Inference Pipeline

- **Test-Time Augmentation** — 8 augmented passes (flips, rotations, brightness jitter) averaged
- **Ben Graham** applied to CV heuristic pipeline for illumination consistency
- **Dynamic ensemble** — heuristic overrides CNN only when CNN confidence < 60% and exactly one heuristic fires

### Security

- Passwords hashed with `werkzeug` PBKDF2-SHA256
- Uploaded files saved with UUID filenames (no directory traversal)
- Server-side MIME validation from magic bytes
- SQLite foreign key enforcement

---

## 📦 Dataset

The model was trained on a balanced dataset of ~4,000 retinal fundus images (1,000 per class).

**Sources used:**
- [Kaggle — Eye Diseases Classification](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification)

Dataset is **not included** in this repository due to size. Download from the link above and organise as:

```
datasets/retinal_dataset/
├── cataract/
├── diabetic_retinopathy/
├── glaucoma/
└── normal/
```

Then set the path in `training_Scripts/retinal_model.py`:

```python
DATA_DIR = Path(r"path/to/your/retinal_dataset")
```

---

## 🤖 Model Weights

Model weights are hosted on Hugging Face due to GitHub's file size limits:

> 📦 **[https://huggingface.co/zenjay07/retinal_model/resolve/main/retinal_model.keras](https://huggingface.co/zenjay07/retinal_model/resolve/main/retinal_model.keras)**

Files to download:
- `retinal_model.keras` — trained EfficientNetB3 (~85MB)
- `class_indices.npy` — class name mapping

---

## ⚠️ Disclaimer

OculusAI is a **research and educational project**. It is not a certified medical device and its predictions are **not a substitute for professional ophthalmological diagnosis**. Always consult a qualified eye-care specialist before making any clinical decisions.

---

## 👤 Author

**SHADOWMONARCH86**
- GitHub: [@SHADOWMONARCH86](https://github.com/SHADOWMONARCH86)

---

<div align="center">
  <sub>Built with TensorFlow · OpenCV · Streamlit</sub>
</div>
