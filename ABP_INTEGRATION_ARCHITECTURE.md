# DermAI — Microservice Architecture & ABP Integration Guide

**Service:** DermAI Clinical Skin Screening Microservice  
**Live Base URL:** `https://dermai-skin-analyser.onrender.com`  
**Swagger API Docs:** `https://dermai-skin-analyser.onrender.com/docs`  
**Inference Engine:** EfficientNet-B0 (10-class ONNX Runtime) + OpenCV Pre-Analysis Guardrails

---

## 1. High-Level Architecture

The mobile app communicates **only with the ABP .NET backend** (using standard ABP JWT authentication). The ABP backend acts as the gateway to the stateless DermAI Python microservice.

```
┌─────────────────────────────────┐
│        Mobile Application       │  (Flutter / React Native / MAUI)
│  - Captures photo & symptoms    │
│  - Sends JWT Bearer token       │
└────────────────┬────────────────┘
                 │ HTTPS + JWT
                 │ POST /api/app/skin-disease/analyze-image
                 ▼
┌─────────────────────────────────┐
│       ABP Framework (.NET)      │  (Your Backend)
│  - Validates user & permissions │
│  - Calls SkinDiseaseAppService  │
│  - Saves screening history/logs │
└────────────────┬────────────────┘
                 │ HTTPS + X-API-Key (optional)
                 │ POST https://dermai-skin-analyser.onrender.com/api/skin/predict
                 ▼
┌─────────────────────────────────┐
│     DermAI AI Microservice      │  (Stateless FastAPI + ONNX Runtime)
│  1. Decode & EXIF auto-orient   │
│  2. OpenCV quality & skin check │  ──► Rejects non-skin images (<3% skin) with HTTP 400
│  3. EfficientNet-B0 inference   │
│  4. Differential & safety flags │
└─────────────────────────────────┘
```

```mermaid
sequenceDiagram
    autonumber
    participant M as Mobile App
    participant A as ABP .NET Backend
    participant D as DermAI Microservice

    M->>A: POST /api/app/skin-disease/analyze-image (Image + JWT)
    A->>D: POST /api/skin/predict (multipart/form-data: file, X-API-Key)
    D->>D: EXIF fix + OpenCV quality & skin check
    alt Non-skin or invalid image
        D-->>A: 400 Bad Request {"detail": "No human skin surface detected..."}
        A-->>M: UserFriendlyException (prompt user to retake photo)
    else Valid skin image
        D->>D: ONNX EfficientNet-B0 (10 classes) + guardrails
        D-->>A: 200 OK (SkinPredictionResponse JSON)
        A->>A: Persist screening result (optional)
        A-->>M: 200 OK (SkinAnalysisResultDto)
    end
```

---

## 2. Microservice API Contract

### A. Health Check
- **Endpoint:** `GET /health`
- **Auth:** Public (no API key required)
- **Response (`200 OK`):**
  ```json
  {
    "status": "healthy",
    "model_loaded": true,
    "supported_classes": [
      "Tinea / Fungal infections (Ringworm)",
      "Eczema / Atopic dermatitis",
      "Contact dermatitis (Allergic & Irritant)",
      "Acne vulgaris & Rosacea",
      "Folliculitis & Bacterial infections",
      "Psoriasis & Lichen Planus",
      "Scabies & Parasitic infestations",
      "Urticaria & Allergic wheals (Hives)",
      "Pigmentary disorders (Melasma & Vitiligo)",
      "Lesion — dermoscopic review recommended"
    ]
  }
  ```

### B. Supported Conditions Metadata
- **Endpoint:** `GET /api/skin/diseases`
- **Auth:** `X-API-Key` header *(only required if `API_KEY` is configured on Render)*
- **Response (`200 OK`):** Returns `classes[]` with `name`, `urgency` (`Routine` | `Moderate` | `High`), and `description`.

### C. Skin Image Screening (Primary Endpoint)
- **Endpoint:** `POST /api/skin/predict`
- **Content-Type:** `multipart/form-data`
- **Form Field:** `file` (JPEG, PNG, or WEBP; max **15 MB**)
- **Optional Header:** `X-API-Key: <your-secret-key>` *(if enabled on Render)*

#### Success Response (`200 OK`)
```json
{
  "predicted_disease": "Tinea / Fungal infections (Ringworm)",
  "confidence": 0.6439,
  "confidence_percentage": "64.39%",
  "confidence_status": "High Certainty",
  "urgency": "Routine",
  "description": "Superficial fungal infection (dermatophytosis)...",
  "clinical_guidance": "Keep the affected area clean and dry...",
  "disclaimer": "This AI tool is for preliminary clinical decision support only and does not replace a licensed medical evaluation.",
  "image_quality": {
    "is_acceptable": true,
    "width": 512,
    "height": 512,
    "sharpness_score": 58.6,
    "sharpness_rating": "Moderate Sharpness",
    "mean_luminance": 128.2,
    "lighting_rating": "Well-balanced Lighting",
    "skin_presence_pct": 92.3,
    "skin_detected": true,
    "warnings": []
  },
  "is_ambiguous_differential": false,
  "differential_diagnosis": [
    { "rank": 1, "condition": "Tinea / Fungal infections (Ringworm)", "probability": 0.6439, "percentage": "64.39%" },
    { "rank": 2, "condition": "Eczema / Atopic dermatitis", "probability": 0.0992, "percentage": "9.92%" },
    { "rank": 3, "condition": "Contact dermatitis (Allergic & Irritant)", "probability": 0.0793, "percentage": "7.93%" }
  ],
  "safety_advisories": [],
  "all_predictions": [ "...all 10 classes ranked..." ]
}
```

#### Error Responses
| HTTP Status | Cause | Recommended ABP / Mobile Action |
| :---: | :--- | :--- |
| **`400 Bad Request`** | Non-skin image (`< 3%` skin chrominance), empty file, or unreadable image | Show `detail` message to user and ask to retake/upload a clear skin photo |
| **`401 Unauthorized`** | Missing or invalid `X-API-Key` header | Verify `SkinDiseaseAiService:ApiKey` in `appsettings.json` |
| **`413 Payload Too Large`** | File exceeds 15 MB | Compress image on mobile before upload |
| **`500 Internal Server Error`** | Unexpected inference failure | Retry once or log server-side |

---

## 3. ABP Framework (.NET) Integration Steps

Ready-to-use C# files are in `abp_integration/`:
1. **`abp_integration/SkinDiseaseDtos.cs`** → Copy to `YourProject.Application.Contracts`
2. **`abp_integration/ISkinDiseaseAppService.cs`** → Copy to `YourProject.Application.Contracts`
3. **`abp_integration/SkinDiseaseAppService.cs`** → Copy to `YourProject.Application`

*(Update the `YourProjectName.SkinDiseases` namespace to match your ABP solution.)*

### Register `HttpClient` in `YourProjectApplicationModule.cs`
```csharp
context.Services.AddHttpClient("SkinDiseaseAiClient", client =>
{
    client.Timeout = TimeSpan.FromSeconds(30); // Standard timeout (use a keep-alive ping like UptimeRobot on /health if on Free Tier)
});
```

### Add Configuration in `appsettings.json`
```json
"SkinDiseaseAiService": {
  "BaseUrl": "https://dermai-skin-analyser.onrender.com",
  "ApiKey": ""
}
```

### Resulting ABP Endpoint for Mobile App
ABP Auto API Controllers automatically expose:
- **`POST /api/app/skin-disease/analyze-image`**

---

## 4. Mobile UI & Clinical Display Guidelines

1. **Image Quality Handling:**
   - If `image_quality.is_acceptable == false` → show **`Retake recommended`** and a retake button.
   - If `image_quality.is_acceptable == true` and `image_quality.warnings.length > 0` → show **`Usable with caution`**.
   - Otherwise → show **`Acceptable`**.
2. **Model Score vs. Medical Diagnosis:** Clearly label `confidence_percentage` as an *Image-Model Score* (not a confirmed diagnosis).
3. **Differential Diagnosis:** Display `differential_diagnosis` (Top 3) with an expandable option for `all_predictions` (all 10 classes).
4. **Safety & Disclaimer:** Always display `safety_advisories` (e.g., low certainty `< 35%`, close differential `< 8%` gap, suspicious lesion `>= 15%`) and the `disclaimer`.

---

## 5. Pre-Analysis Clinical Questionnaire (Mobile UI Reference)

Before calling the screening endpoint (or while the user uploads a photo), the reference UI collects **6 brief clinical questions**. These answers are **not** sent to `/api/skin/predict` and **never alter the image-model score** — instead, the mobile/ABP app uses them to display the **"Your Symptoms"** summary chips, persist patient intake context, and trigger **Red-Flag Emergency Warnings**.

| Step | Question | Selection Type | Options (`key`: Label) |
| :-: | :--- | :--- | :--- |
| **1** | **How long have you noticed this condition?** | Single-select | `today`: Just today<br>`days`: 2–7 days<br>`weeks`: 1–4 weeks<br>`months`: 1–6 months<br>`long`: More than 6 months |
| **2** | **What symptoms are you experiencing?** | Multi-select | `itching`: Itching / Pruritus<br>`pain`: Pain / Tenderness<br>`burning`: Burning / Stinging<br>`redness`: Redness / Erythema<br>`dryness`: Dryness / Roughness<br>`swelling`: Swelling / Edema<br>`scaling`: Scaling / Flaking<br>`blistering`: Blistering / Vesicles<br>`discharge`: Discharge / Crusting / Oozing |
| **3** | **Where on your body is the condition located?** | Multi-select | `face`, `scalp`, `neck`, `arms`, `hands`, `chest`, `back`, `legs`, `widespread` *(Widespread / Multiple)* |
| **4** | **How has it evolved over time?** | Single-select | `worse`: Progressively worsening<br>`same`: Stable<br>`improving`: Improving<br>`flares`: Comes and goes (Flares up) |
| **5** | **Any suspected triggers or recent exposures?** | Multi-select *(with `none` mutually exclusive)* | `soap`: New soap, skincare, cosmetic, or detergent<br>`medication`: New medication or supplement<br>`food`: Specific food or allergen ingestion<br>`sun`: Sun exposure or excessive heat/sweat<br>`stress`: High psychological stress or acute illness<br>`insect`: Insect bite, animal, or outdoor plant contact<br>`none`: No identifiable trigger |
| **6** | **Has this condition occurred in the past?** | Single-select | `first`: First occurrence<br>`resolved`: Resolved previously on own<br>`treated`: Treated with meds previously<br>`recurring`: Known chronic condition |

### Red-Flag Emergency Rules (Client / ABP Triage)
Show an urgent medical warning banner in the mobile report if any of these combinations match:
1. `swelling` + `today` + predicted condition includes `Urticaria` → Warn about potential anaphylaxis (seek emergency care if breathing/throat symptoms occur).
2. `predicted_disease == "Lesion — dermoscopic review recommended"` + `worse` → Warn that an actively changing lesion requires urgent in-person dermoscopy.
3. `swelling` + `blistering` + `worse` → Warn about possible severe cutaneous reaction requiring prompt medical care today.
