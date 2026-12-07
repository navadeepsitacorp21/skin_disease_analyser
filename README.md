# DermAI — Clinical Skin Disease Screening Studio & ABP Integration

Production-grade clinical AI screening service powered by **EfficientNet-B0** (`best_model_10class.pth`) covering 10 major dermatological conditions aligned with Indian OPD epidemiology, featuring OpenCV pre-analysis image quality guardrails, clinical confidence calibration, and full ABP Framework (.NET) integration.

---

## 🚀 How to Run the Project

### Option 1: 1-Click Launch (Easiest)
Simply double-click the batch file in File Explorer:
👉 **[run_service.bat](file:///c:/Users/A%20Navadeep%20Reddy/Documents/Skin_disease_analyser/run_service.bat)**

*This starts the server and automatically opens the clinical screening UI in your default browser.*

---

### Option 2: Run via Terminal / PowerShell
Open PowerShell or Command Prompt in this folder:
```powershell
cd "c:\Users\A Navadeep Reddy\Documents\Skin_disease_analyser"
python -m uvicorn api:app --host 127.0.0.1 --port 5000 --reload
```

Then visit:
* 🌐 **Interactive Screening Studio:** [http://localhost:5000](http://localhost:5000)
* 📑 **Interactive Swagger API Docs:** [http://localhost:5000/docs](http://localhost:5000/docs)

---

### Option 3: Run Batch Evaluation on Test Images
To evaluate all test images in the terminal with full quality and differential metrics:
```powershell
python run_batch_test.py
```

---

## 🌟 Clinical Screening UI Features

* **Multi-Modal Screening Workflow:**
  1. Image upload (Drag-and-drop, file picker, clipboard <kbd>Ctrl+V</kbd>, and smartphone camera support).
  2. 6-step guided clinical symptom questionnaire (Duration, Symptoms, Location, Progression, Triggers, Recurrence).
  3. Red-flag emergency screening for immediate life-threatening alerts.
* **Pre-Analysis Image Quality Guardrail (OpenCV):**
  - **Blur / Sharpness Check:** Laplacian variance detection (flags blurry/out-of-focus photos).
  - **Lighting & Glare Analysis:** Detects underexposed (too dark) or overexposed (flash glare) images.
  - **Skin Chrominance Check:** YCrCb human skin tone heuristic.
* **Clinical Differential Diagnosis Card:**
  - Displays ranked Top 3 Differential conditions with comparative probability margins.
  - Confidence tiering (*High Certainty*, *Moderate Certainty*, *Low Certainty / Ambiguous*).
  - Safety advisories for atypical lesion features and close differential overlaps.
* **Clinical Report Export:** One-click print-to-PDF optimized summary.

---

## 🔬 10 Supported Clinical Conditions

1. `Tinea / Fungal infections (Ringworm)` (Routine)
2. `Eczema / Atopic dermatitis` (Routine)
3. `Contact dermatitis (Allergic & Irritant)` (Routine)
4. `Acne vulgaris & Rosacea` (Routine)
5. `Folliculitis & Bacterial infections` (Routine)
6. `Psoriasis & Lichen Planus` (Routine)
7. `Scabies & Parasitic infestations` (Moderate)
8. `Urticaria & Allergic wheals (Hives)` (Moderate)
9. `Pigmentary disorders (Melasma & Vitiligo)` (Routine)
10. `Lesion — dermoscopic review recommended` (High Priority)

---

## 🔌 API Endpoints & ABP Framework Integration

* `GET /health`: Model status and active 10-class clinical panel.
* `GET /api/skin/diseases`: Metadata, urgency ratings, and care guidance for all 10 classes.
* `POST /api/skin/predict`: Accepts image upload (`multipart/form-data`) and returns full differential diagnosis, confidence status, quality metrics, and safety advisories.

Ready-to-copy ABP Framework C# integration files are located in [abp_integration/](file:///c:/Users/A%20Navadeep%20Reddy/Documents/Skin_disease_analyser/abp_integration):
- `SkinDiseaseDtos.cs`: Full C# DTOs including guardrail structures.
- `ISkinDiseaseAppService.cs`: Application service interface.
- `SkinDiseaseAppService.cs`: Implementation calling the FastAPI backend via `IHttpClientFactory`.
