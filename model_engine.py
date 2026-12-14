
import io
import os
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except ImportError:
    ORT_AVAILABLE = False

# --------------------------------------------------------------------------------------
# 10 TARGET CLINICAL CLASSES (INDIAN DERMATOLOGY FOCUS)
# --------------------------------------------------------------------------------------
CLASSES_10 = [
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

CLASSES_5 = [
    "Eczema / dermatitis",
    "Urticaria / allergic reaction",
    "Folliculitis / acne-like",
    "Psoriasis / papulosquamous",
    "Lesion — dermoscopic review recommended"
]

DISEASE_INFO = {
    # 1. Tinea / Fungal
    "Tinea / Fungal infections (Ringworm)": {
        "description": "Superficial fungal infection (dermatophytosis) marked by circular or ring-shaped scaly patches with raised erythematous borders and central clearing. Highly prevalent in warm, humid climates.",
        "urgency": "Routine",
        "guidance": "Keep the affected area clean and dry. Avoid sharing towels, combs, or clothing. Over-the-counter or prescribed topical antifungals (e.g., clotrimazole, terbinafine, luliconazole) are effective. Strictly avoid steroid creams as they worsen fungal spread."
    },
    # 2. Eczema
    "Eczema / Atopic dermatitis": {
        "description": "Chronic inflammatory pruritic skin condition characterized by dry, red, itchy, and thickened (lichenified) skin patches. Frequently flares with environmental changes or allergen exposure.",
        "urgency": "Routine",
        "guidance": "Moisturize frequently with thick, fragrance-free emollients immediately after bathing. Avoid harsh soaps, hot water, and known irritants. Mild topical corticosteroids or calcineurin inhibitors may be prescribed for acute flares."
    },
    # 3. Contact Dermatitis
    "Contact dermatitis (Allergic & Irritant)": {
        "description": "Localized skin reaction triggered by direct contact with a specific irritant or allergen (such as hair dye/PPD, cement, footwear rubber, nickel, detergents, or parthenium weed).",
        "urgency": "Routine",
        "guidance": "Identify and eliminate contact with the suspected trigger. Wash the skin immediately after any accidental exposure. Apply cold compresses and soothing barrier creams or prescribed topical steroids."
    },
    # 4. Acne
    "Acne vulgaris & Rosacea": {
        "description": "Inflammation of the pilosebaceous units presenting with comedones (blackheads/whiteheads), red papules, pustules, or deeper inflammatory nodules on the face, chest, or back.",
        "urgency": "Routine",
        "guidance": "Cleanse gently twice daily with a non-comedogenic foaming cleanser containing salicylic acid or benzoyl peroxide. Avoid picking or squeezing lesions to prevent post-inflammatory hyperpigmentation (dark spots) and scarring."
    },
    # 5. Folliculitis / Bacterial
    "Folliculitis & Bacterial infections": {
        "description": "Superficial or deep infection/inflammation of hair follicles or skin by bacteria (commonly Staphylococcus aureus), producing tender red bumps, boils (furuncles), or honey-colored crusts (impetigo).",
        "urgency": "Routine",
        "guidance": "Maintain good hygiene, avoid shaving over active lesions, wear loose-fitting breathable clothing, and apply warm compresses. Topical or oral antibacterial agents may be prescribed by a physician."
    },
    # 6. Psoriasis / Lichen Planus
    "Psoriasis & Lichen Planus": {
        "description": "Chronic autoimmune papulosquamous conditions presenting as well-demarcated silvery scaly plaques (Psoriasis) or violaceous (purple), pruritic, flat-topped polygonal papules (Lichen Planus).",
        "urgency": "Routine",
        "guidance": "Maintain daily skin hydration. Medical management includes topical corticosteroids, vitamin D analogues, or phototherapy. Any accompanying joint pain warrants clinical screening for psoriatic arthritis."
    },
    # 7. Scabies
    "Scabies & Parasitic infestations": {
        "description": "Highly contagious parasitic skin infestation caused by Sarcoptes scabiei mites. Classic presentation includes intensely itchy small papules, excoriations, and linear burrows in finger webs, wrists, and waistline, worse at night.",
        "urgency": "Moderate",
        "guidance": "Requires prescription permethrin 5% cream applied from neck to toes, or oral ivermectin. All household members and close contacts must be treated simultaneously, and all bedsheets/clothing washed in hot water."
    },
    # 8. Urticaria
    "Urticaria & Allergic wheals (Hives)": {
        "description": "Acute or chronic allergic reaction causing transient, intensely itchy raised wheals that move around the body. Often triggered by foods, medications, viral infections, dust mites, or extreme heat.",
        "urgency": "Moderate",
        "guidance": "Non-sedating oral antihistamines (cetirizine, fexofenadine, bilastine) are the standard first-line treatment. Seek emergency care immediately if accompanied by lip/tongue swelling, hoarseness, or difficulty breathing."
    },
    # 9. Pigmentary
    "Pigmentary disorders (Melasma & Vitiligo)": {
        "description": "Melanocyte dysfunction resulting in hyperpigmented brown/grey facial patches (Melasma) or depigmented milky-white macules (Vitiligo). Very common concern in South Asian skin tones.",
        "urgency": "Routine",
        "guidance": "Broad-spectrum sunscreen (SPF 50+ with blue light/iron oxide protection) is essential daily. Dermatologists manage these with topical depigmenting agents (azelaic acid, kojic acid) or targeted phototherapy."
    },
    # 10. Lesion
    "Lesion — dermoscopic review recommended": {
        "description": "Pigmented, irregular, or atypical cutaneous lesion (such as a changing mole, seborrheic keratosis, or suspected dysplastic growth) requiring specialized dermoscopic evaluation.",
        "urgency": "High",
        "guidance": "Please schedule an in-person clinical dermoscopy examination with a qualified dermatologist promptly to evaluate the lesion and rule out malignancy."
    },
    # Legacy 5-class aliases
    "Eczema / dermatitis": {
        "description": "Inflammation of the skin characterized by itchy, red, and dry patches.",
        "urgency": "Routine",
        "guidance": "Moisturize frequently, avoid known irritants or allergens, and consult a healthcare provider for topical treatments if symptoms persist."
    },
    "Urticaria / allergic reaction": {
        "description": "Raised, itchy wheals or hives commonly triggered by allergic reactions, infections, or stress.",
        "urgency": "Moderate",
        "guidance": "Over-the-counter antihistamines may help relieve symptoms. Seek immediate medical emergency care if accompanied by swelling of lips/throat or difficulty breathing."
    },
    "Folliculitis / acne-like": {
        "description": "Inflammation or infection of hair follicles resulting in red bumps, pimples, or pustules.",
        "urgency": "Routine",
        "guidance": "Keep the area clean, avoid popping or squeezing lesions, and use mild antibacterial or acne-friendly cleansers. See a doctor if worsening or painful."
    },
    "Psoriasis / papulosquamous": {
        "description": "Chronic autoimmune condition causing rapid skin cell buildup, producing scaly, silvery plaques.",
        "urgency": "Routine",
        "guidance": "Consult a dermatologist for specialized treatment plans, which may include topical corticosteroids, phototherapy, or systemic therapies."
    }
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Candidate paths for weights: prefer ONNX if torch is absent or USE_ONNX=true, else 10-class .pth
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ONNX_10_PATH = os.path.join(BASE_DIR, "best_model_10class.onnx")
MODEL_10_PATH = os.path.join(BASE_DIR, "best_model_10class.pth")
MODEL_5_PATH = os.path.join(BASE_DIR, "best_model.pth")


def preprocess_numpy(pil_image: Image.Image) -> np.ndarray:
    resized = pil_image.resize((224, 224), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0).astype(np.float32)


def get_default_weights_path():
    use_onnx = os.getenv("USE_ONNX", "false").lower() == "true"
    if (use_onnx or not TORCH_AVAILABLE) and os.path.exists(ONNX_10_PATH):
        return ONNX_10_PATH
    if os.path.exists(MODEL_10_PATH):
        return MODEL_10_PATH
    if os.path.exists(ONNX_10_PATH) and ORT_AVAILABLE:
        return ONNX_10_PATH
    return MODEL_5_PATH


# Global active classes list (auto-updated when model loads)
CLASSES = CLASSES_10 if (os.path.exists(MODEL_10_PATH) or os.path.exists(ONNX_10_PATH)) else CLASSES_5


def load_model(weights_path: str = None, device: str = "cpu"):
    global CLASSES
    if weights_path is None:
        weights_path = get_default_weights_path()

    if not os.path.exists(weights_path):
        for candidate in ("best_model_10class.onnx", "best_model_10class.pth", "best_model.pth"):
            if os.path.exists(candidate):
                weights_path = candidate
                break
        else:
            raise FileNotFoundError(f"Model weights file not found at: {weights_path}")

    # Lightweight ONNX Runtime backend (ideal for 512MB Render Free Tier)
    if weights_path.endswith(".onnx"):
        if not ORT_AVAILABLE:
            raise RuntimeError("onnxruntime is not installed. Install onnxruntime to run .onnx models.")
        session = ort.InferenceSession(weights_path, providers=["CPUExecutionProvider"])
        output_shape = session.get_outputs()[0].shape
        num_classes = output_shape[-1] if isinstance(output_shape[-1], int) else 10
        CLASSES = CLASSES_10 if num_classes == 10 else (CLASSES_5 if num_classes == 5 else [f"Class {i}" for i in range(num_classes)])
        print(f"Loading ONNX {weights_path} (Detected {len(CLASSES)} classes)...")
        return session

    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is not installed and no .onnx weights file was found.")

    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    # Detect number of classes from classifier weight shape
    classifier_key = "classifier.1.weight"
    if classifier_key in state_dict:
        num_classes = state_dict[classifier_key].shape[0]
    else:
        # Fallback inspection of any linear classifier layer
        classifier_keys = [k for k in state_dict.keys() if "classifier" in k and "weight" in k]
        num_classes = state_dict[classifier_keys[-1]].shape[0] if classifier_keys else 10

    # Retrieve or infer class names
    if "classes" in checkpoint and isinstance(checkpoint["classes"], list):
        CLASSES = checkpoint["classes"]
    elif num_classes == 10:
        CLASSES = CLASSES_10
    elif num_classes == 5:
        CLASSES = CLASSES_5
    else:
        CLASSES = [f"Class {i}" for i in range(num_classes)]

    print(f"Loading {weights_path} (Detected {len(CLASSES)} classes: {num_classes} outputs)...")

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features, num_classes)
    )

    # Adapt keys if checkpoint has classifier.1 vs direct
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


def assess_image_quality(pil_image: Image.Image) -> dict:
    """
    Evaluates clinical image quality before deep learning inference:
    1. Resolution sufficiency (minimum diagnostic detail)
    2. Focus / Blur detection via Laplacian variance
    3. Exposure & Lighting analysis (underexposure / flash glare)
    4. Approximate skin tone presence (via YCrCb color space heuristic)
    """
    w, h = pil_image.size
    warnings = []

    # 1. Resolution Check
    is_res_low = (w < 160 or h < 160)
    if is_res_low:
        warnings.append(f"Low resolution ({w}x{h} px). Dermatology evaluation requires at least 200x200 px for accurate lesion texture analysis.")

    # Cap working copy to 1024px max side to prevent memory spikes on 24-48MP phone photos (safe for 512MB containers)
    if max(w, h) > 1024:
        work_img = pil_image.copy()
        work_img.thumbnail((1024, 1024), Image.BILINEAR)
        img_np = np.array(work_img)
    else:
        img_np = np.array(pil_image)

    # Convert to OpenCV BGR / Gray
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 2. Blur / Sharpness (Laplacian variance)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if laplacian_var < 35.0:
        sharpness_rating = "Blurry / Out of Focus"
        warnings.append(f"Image appears blurry or out-of-focus (sharpness score: {laplacian_var:.1f}). Please retake with steady hands and clear focus.")
    elif laplacian_var < 90.0:
        sharpness_rating = "Moderate Sharpness"
    else:
        sharpness_rating = "Sharp"

    # 3. Lighting & Exposure
    mean_luminance = float(np.mean(gray))
    overexposed_pct = float(np.mean(gray >= 250) * 100.0)

    if mean_luminance < 40.0:
        lighting_rating = "Underexposed / Too Dark"
        warnings.append("Image is poorly lit or too dark. Please take photo under bright daylight or room lighting.")
    elif mean_luminance > 220.0 or overexposed_pct > 20.0:
        lighting_rating = "Overexposed / Flash Glare"
        warnings.append("Significant flash reflection or glare detected. Please disable flash or angle away to avoid reflective hotspotting.")
    else:
        lighting_rating = "Well-balanced Lighting"

    # 4. Skin Tone Distribution Heuristic (YCrCb color space, inclusive for Fitzpatrick I-VI & erythema)
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin_mask = (cr >= 130) & (cr <= 185) & (cb >= 75) & (cb <= 130)
    skin_pct = float(np.mean(skin_mask) * 100.0)

    is_skin_detected = bool(skin_pct >= 8.0)
    if not is_skin_detected:
        warnings.append("Low skin surface chrominance detected. Please verify the photo is centered on skin.")

    is_acceptable = bool((laplacian_var >= 25.0) and (mean_luminance >= 30.0) and (skin_pct >= 3.0) and not is_res_low)

    return {
        "is_acceptable": bool(is_acceptable),
        "width": int(w),
        "height": int(h),
        "sharpness_score": float(round(laplacian_var, 1)),
        "sharpness_rating": str(sharpness_rating),
        "mean_luminance": float(round(mean_luminance, 1)),
        "lighting_rating": str(lighting_rating),
        "skin_presence_pct": float(round(skin_pct, 1)),
        "skin_detected": bool(is_skin_detected),
        "warnings": [str(x) for x in warnings]
    }


def predict_image(model, image_bytes: bytes, device: str = "cpu") -> dict:
    try:
        raw_image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(raw_image)
        image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as err:
        raise ValueError(f"Unable to decode image: {err}")

    # Assess physical image quality prior to inference
    quality = assess_image_quality(image)

    # Hard block for non-skin images (walls, documents, landscapes, objects)
    if quality["skin_presence_pct"] < 3.0:
        raise ValueError(
            f"No human skin surface detected in the uploaded image ({quality['skin_presence_pct']}% skin match). "
            "Please upload a clear, well-lit photo centered on the affected skin area."
        )

    input_np = preprocess_numpy(image)

    if ORT_AVAILABLE and isinstance(model, ort.InferenceSession):
        input_name = model.get_inputs()[0].name
        logits = model.run(None, {input_name: input_np})[0][0]
        exp_logits = np.exp(logits - np.max(logits))
        probabilities = exp_logits / np.sum(exp_logits)
    else:
        tensor = torch.from_numpy(input_np).to(device)
        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.softmax(outputs, dim=1)[0].cpu().numpy()

    top_idx = int(probabilities.argmax())
    predicted_class = CLASSES[top_idx]
    confidence = float(probabilities[top_idx])

    all_scores = [
        {
            "class_name": cls_name,
            "probability": round(float(prob), 4),
            "percentage": f"{round(float(prob) * 100, 2)}%"
        }
        for cls_name, prob in zip(CLASSES, probabilities)
    ]
    all_scores.sort(key=lambda x: x["probability"], reverse=True)

    # 1. Clinical Confidence Tier
    if confidence >= 0.55:
        confidence_status = "High Certainty"
    elif confidence >= 0.35:
        confidence_status = "Moderate Certainty"
    else:
        confidence_status = "Low Certainty (Ambiguous Presentation)"

    # 2. Differential Diagnosis & Ambiguity Margin
    top1_prob = all_scores[0]["probability"]
    top2_prob = all_scores[1]["probability"]
    diff_margin = round(top1_prob - top2_prob, 4)
    is_ambiguous_differential = bool(diff_margin < 0.08)

    differential_diagnosis = [
        {
            "rank": idx + 1,
            "condition": s["class_name"],
            "probability": s["probability"],
            "percentage": s["percentage"]
        }
        for idx, s in enumerate(all_scores[:3])
    ]

    # 3. Clinical Safety Advisories
    safety_advisories = []
    
    # Add quality warnings
    safety_advisories.extend(quality["warnings"])

    # High-Risk Lesion Advisory (if suspicious lesion >= 15% but not #1)
    lesion_match = next((x for x in all_scores if "Lesion" in x["class_name"]), None)
    if lesion_match and top_idx != 9 and lesion_match["probability"] >= 0.15:
        safety_advisories.append(
            f"Suspicious Lesion Advisory: Even though not the primary diagnosis, atypical lesion features were flagged ({lesion_match['percentage']} probability). In-person clinical dermoscopy is strongly advised."
        )

    # Ambiguity Advisory
    if is_ambiguous_differential:
        safety_advisories.append(
            f"Differential Screening Alert: Visual overlap detected between '{all_scores[0]['class_name']}' ({all_scores[0]['percentage']}) and '{all_scores[1]['class_name']}' ({all_scores[1]['percentage']}). Close clinical correlation is required."
        )

    # Low Certainty Advisory
    if confidence < 0.35:
        safety_advisories.append(
            "Low Diagnostic Certainty: Model probability is under 35%. Please do not initiate self-treatment without physician examination."
        )

    info = DISEASE_INFO.get(predicted_class, {
        "description": "Dermatological condition requiring clinical correlation.",
        "urgency": "Routine",
        "guidance": "Consult a healthcare provider or dermatologist for an in-person physical examination."
    })

    return {
        "predicted_disease": predicted_class,
        "confidence": round(confidence, 4),
        "confidence_percentage": f"{round(confidence * 100, 2)}%",
        "confidence_status": confidence_status,
        "urgency": info.get("urgency", "Routine"),
        "description": info.get("description", ""),
        "clinical_guidance": info.get("guidance", ""),
        "disclaimer": "This AI tool is for preliminary clinical decision support only and does not replace a licensed medical evaluation.",
        "image_quality": quality,
        "is_ambiguous_differential": is_ambiguous_differential,
        "differential_diagnosis": differential_diagnosis,
        "safety_advisories": safety_advisories,
        "all_predictions": all_scores
    }
