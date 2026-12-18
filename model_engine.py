
import io
import os
import json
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
        "guidance": "Keep the affected area clean and dry, and avoid sharing towels, combs, or clothing. Strictly avoid unprescribed steroid creams as they worsen fungal spread. Consult a physician or dermatologist for appropriate care."
    },
    # 2. Eczema
    "Eczema / Atopic dermatitis": {
        "description": "Chronic inflammatory pruritic skin condition characterized by dry, red, itchy, and thickened (lichenified) skin patches. Frequently flares with environmental changes or allergen exposure.",
        "urgency": "Routine",
        "guidance": "Moisturize frequently with thick, fragrance-free emollients immediately after bathing. Avoid harsh soaps, hot water, and known irritants. Consult a physician or dermatologist if flares persist or worsen."
    },
    # 3. Contact Dermatitis
    "Contact dermatitis (Allergic & Irritant)": {
        "description": "Localized skin reaction triggered by direct contact with a specific irritant or allergen (such as hair dye/PPD, cement, footwear rubber, nickel, detergents, or parthenium weed).",
        "urgency": "Routine",
        "guidance": "Identify and avoid contact with the suspected trigger. Wash the skin gently after accidental exposure and apply cool compresses or a soothing barrier moisturizer. Consult a dermatologist if episodes recur."
    },
    # 4. Acne
    "Acne vulgaris & Rosacea": {
        "description": "Inflammation of the pilosebaceous units presenting with comedones (blackheads/whiteheads), red papules, pustules, or deeper inflammatory nodules on the face, chest, or back.",
        "urgency": "Routine",
        "guidance": "Cleanse gently twice daily with a mild, non-comedogenic cleanser. Avoid picking or squeezing lesions to prevent dark spots and scarring. Consult a dermatologist if lesions are painful, cystic, or scarring."
    },
    # 5. Folliculitis / Bacterial
    "Folliculitis & Bacterial infections": {
        "description": "Superficial or deep infection/inflammation of hair follicles or skin by bacteria (commonly Staphylococcus aureus), producing tender red bumps, boils (furuncles), or honey-colored crusts (impetigo).",
        "urgency": "Routine",
        "guidance": "Maintain gentle hygiene, avoid shaving over active lesions, wear loose-fitting breathable clothing, and apply warm compresses. Seek clinician assessment if lesions worsen, spread, or become painful."
    },
    # 6. Psoriasis / Lichen Planus
    "Psoriasis & Lichen Planus": {
        "description": "Chronic autoimmune papulosquamous conditions presenting as well-demarcated silvery scaly plaques (Psoriasis) or violaceous (purple), pruritic, flat-topped polygonal papules (Lichen Planus).",
        "urgency": "Routine",
        "guidance": "Maintain daily skin hydration and avoid picking or scratching plaques. Consult a dermatologist for confirmation and a long-term care plan; any accompanying joint pain warrants clinical evaluation."
    },
    # 7. Scabies
    "Scabies & Parasitic infestations": {
        "description": "Highly contagious parasitic skin infestation caused by Sarcoptes scabiei mites. Classic presentation includes intensely itchy small papules, excoriations, and linear burrows in finger webs, wrists, and waistline, worse at night.",
        "urgency": "Moderate",
        "guidance": "Avoid close skin-to-skin contact and wash all bedsheets and clothing in hot water. Prompt in-person medical evaluation is recommended so appropriate care can be arranged for you and close household contacts."
    },
    # 8. Urticaria
    "Urticaria & Allergic wheals (Hives)": {
        "description": "Acute or chronic allergic reaction causing transient, intensely itchy raised wheals that move around the body. Often triggered by foods, medications, viral infections, dust mites, or extreme heat.",
        "urgency": "Moderate",
        "guidance": "Avoid suspected triggers, wear loose clothing, and apply cool compresses to soothe itching. Seek emergency care immediately if accompanied by lip/tongue swelling, hoarseness, or difficulty breathing."
    },
    # 9. Pigmentary
    "Pigmentary disorders (Melasma & Vitiligo)": {
        "description": "Melanocyte dysfunction resulting in hyperpigmented brown/grey facial patches (Melasma) or depigmented milky-white macules (Vitiligo). Very common concern in South Asian skin tones.",
        "urgency": "Routine",
        "guidance": "Use daily broad-spectrum sun protection and avoid unverified bleaching creams. Consult a dermatologist for a clinical examination and safe, tailored pigment management options."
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
        "guidance": "Moisturize frequently, avoid known irritants or allergens, and consult a healthcare provider if symptoms persist."
    },
    "Urticaria / allergic reaction": {
        "description": "Raised, itchy wheals or hives commonly triggered by allergic reactions, infections, or stress.",
        "urgency": "Moderate",
        "guidance": "Avoid suspected triggers and apply cool compresses to soothe itching. Seek immediate medical emergency care if accompanied by swelling of lips/throat or difficulty breathing."
    },
    "Folliculitis / acne-like": {
        "description": "Inflammation or infection of hair follicles resulting in red bumps, pimples, or pustules.",
        "urgency": "Routine",
        "guidance": "Keep the area clean, avoid popping or squeezing lesions, and use mild cleansers. See a doctor if worsening or painful."
    },
    "Psoriasis / papulosquamous": {
        "description": "Chronic autoimmune condition causing rapid skin cell buildup, producing scaly, silvery plaques.",
        "urgency": "Routine",
        "guidance": "Maintain daily skin hydration and consult a dermatologist for confirmation and a tailored management plan."
    }
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Candidate paths for weights: prefer ONNX if torch is absent or USE_ONNX=true, else 10-class .pth
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ONNX_10_PATH = os.path.join(BASE_DIR, "best_model_10class.onnx")
MODEL_10_PATH = os.path.join(BASE_DIR, "best_model_10class.pth")
MODEL_5_PATH = os.path.join(BASE_DIR, "best_model.pth")
SKIN_GATE_PATH = os.path.join(BASE_DIR, "skin_gate.onnx")
IMAGENET_GATE_PATH = os.path.join(BASE_DIR, "imagenet_gate.onnx")
IMAGENET_CLASSES_PATH = os.path.join(BASE_DIR, "imagenet_classes.json")
_skin_gate_session = None
_imagenet_gate_session = None
_imagenet_classes = None

NON_SKIN_IMAGENET_KEYWORDS = (
    "book jacket", "comic book", "menu", "web site", "envelope", "scoreboard", "street sign", "traffic light",
    "palace", "church", "monastery", "castle", "cinema", "library", "mosque", "barn", "greenhouse",
    "boathouse", "mobile home", "patio", "bridge", "viaduct", "fountain", "obelisk", "stone wall", "brick",
    "tile roof", "window screen", "shoji", "bookcase", "wardrobe", "desk", "dining table", "park bench",
    "suit", "trench coat", "jersey", "jean", "cardigan", "sweatshirt", "academic gown", "vestment", "kimono",
    "laptop", "desktop computer", "monitor", "screen", "television", "cellular telephone", "keyboard",
    "sports car", "convertible", "minivan", "limousine", "cab", "jeep", "pickup", "tractor", "airliner",
    "valley", "cliff", "lakeside", "seashore", "alp", "volcano", "coral reef", "promontory",
    "cardboard", "carton", "crate", "doormat", "prayer rug", "quilt", "pillow"
)


def get_skin_gate_session():
    global _skin_gate_session
    if _skin_gate_session is None and ORT_AVAILABLE and os.path.exists(SKIN_GATE_PATH):
        _skin_gate_session = ort.InferenceSession(SKIN_GATE_PATH, providers=["CPUExecutionProvider"])
        print(f"Loaded Skin Gatekeeper ONNX: {SKIN_GATE_PATH}")
    return _skin_gate_session


def get_imagenet_gate():
    global _imagenet_gate_session, _imagenet_classes
    if _imagenet_gate_session is None and ORT_AVAILABLE and os.path.exists(IMAGENET_GATE_PATH) and os.path.exists(IMAGENET_CLASSES_PATH):
        _imagenet_gate_session = ort.InferenceSession(IMAGENET_GATE_PATH, providers=["CPUExecutionProvider"])
        with open(IMAGENET_CLASSES_PATH, "r", encoding="utf-8") as f:
            _imagenet_classes = json.load(f)
        print(f"Loaded ImageNet-1K Rejector ONNX: {IMAGENET_GATE_PATH}")
    return _imagenet_gate_session, _imagenet_classes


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

    # Center 50%x50% region skin coverage (where the lesion/rash should be framed)
    mh, mw = skin_mask.shape
    center_mask = skin_mask[mh // 4 : 3 * mh // 4, mw // 4 : 3 * mw // 4]
    center_skin_pct = float(np.mean(center_mask) * 100.0)

    # 5. Scene / Poster / Graphic / Document / Flat-surface / Erythema variation heuristics
    edge_density_pct = float(np.mean(cv2.Canny(gray, 100, 200) > 0) * 100.0)
    dark_bg_pct = float(np.mean(gray < 25) * 100.0)
    gray_std = float(np.std(gray))
    erythema_std = float(np.std(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:, :, 1]))
    is_flat_surface = bool(gray_std < 7.0)
    if is_flat_surface:
        warnings.append("Image appears to be a uniform or flat surface with no visible skin lesion.")

    # Optional distant-person / multi-person check via built-in OpenCV Haar cascade
    face_count = 0
    max_face_ratio = 0.0
    try:
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(cascade_path):
            face_clf = cv2.CascadeClassifier(cascade_path)
            faces = face_clf.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
            face_count = len(faces)
            if face_count > 0:
                max_face_ratio = max(float(fw) / float(mw) for (_, _, fw, _) in faces)
    except Exception:
        pass

    is_skin_detected = bool(skin_pct >= 15.0 and center_skin_pct >= 15.0)
    if not is_skin_detected:
        warnings.append("Low skin surface chrominance detected. Please verify the photo is centered on skin.")

    is_poster_or_scene = bool(
        (face_count >= 2)
        or (face_count == 1 and max_face_ratio < 0.22 and skin_pct < 45.0)
        or (skin_pct < 35.0 and (dark_bg_pct > 25.0 or edge_density_pct > 12.0))
    )
    if is_poster_or_scene:
        warnings.append("Image appears to be a non-clinical scene, graphic, or distant photo rather than a close-up skin area.")

    is_acceptable = bool(
        (laplacian_var >= 25.0)
        and (mean_luminance >= 30.0)
        and (skin_pct >= 15.0)
        and (center_skin_pct >= 15.0)
        and not is_poster_or_scene
        and not is_flat_surface
        and not is_res_low
    )

    return {
        "is_acceptable": bool(is_acceptable),
        "width": int(w),
        "height": int(h),
        "sharpness_score": float(round(laplacian_var, 1)),
        "sharpness_rating": str(sharpness_rating),
        "mean_luminance": float(round(mean_luminance, 1)),
        "lighting_rating": str(lighting_rating),
        "skin_presence_pct": float(round(skin_pct, 1)),
        "center_skin_pct": float(round(center_skin_pct, 1)),
        "skin_detected": bool(is_skin_detected),
        "is_poster_or_scene": bool(is_poster_or_scene),
        "is_flat_surface": bool(is_flat_surface),
        "erythema_std": float(round(erythema_std, 2)),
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

    input_np = preprocess_numpy(image)

    if quality.get("is_flat_surface"):
        raise ValueError(
            "No visible skin lesion or texture detected (image appears to be a uniform/flat surface). "
            "Please upload a clear close-up photo of the affected skin area."
        )

    # ML Binary Skin vs. Non-Skin Gatekeeper (MobileNetV3-Small ONNX)
    gate_session = get_skin_gate_session()
    if gate_session is not None:
        gate_in = gate_session.get_inputs()[0].name
        gate_logits = gate_session.run(None, {gate_in: input_np})[0][0]
        gate_exp = np.exp(gate_logits - np.max(gate_logits))
        gate_probs = gate_exp / np.sum(gate_exp)
        skin_prob = float(gate_probs[1])  # class 0: non_skin, class 1: skin
        if skin_prob < 0.50:
            raise ValueError(
                f"No human skin lesion or skin surface detected (skin confidence: {skin_prob*100:.1f}%). "
                "Please upload a clear close-up photo of the affected skin area."
            )
    else:
        # Fallback OpenCV color heuristics when skin_gate.onnx is absent
        if quality["skin_presence_pct"] < 15.0 or quality["center_skin_pct"] < 15.0:
            raise ValueError(
                f"No close-up human skin surface detected (skin: {quality['skin_presence_pct']}%, center: {quality['center_skin_pct']}%). "
                "Please upload a clear, well-lit close-up photo centered on the affected skin area."
            )

    if quality.get("is_poster_or_scene"):
        raise ValueError(
            "The uploaded image appears to be a poster, graphic, document, or distant scene rather than a close-up skin photo. "
            "Please upload a close-up photo of the affected skin area only."
        )

    # Zero-training semantic non-skin rejector (ImageNet-1K MobileNetV3-Small ONNX)
    inet_sess, inet_cats = get_imagenet_gate()
    if inet_sess is not None and inet_cats:
        inet_in = inet_sess.get_inputs()[0].name
        inet_logits = inet_sess.run(None, {inet_in: input_np})[0][0]
        inet_exp = np.exp(inet_logits - np.max(inet_logits))
        inet_probs = inet_exp / np.sum(inet_exp)
        top_inet_idx = int(np.argmax(inet_probs))
        top_inet_prob = float(inet_probs[top_inet_idx])
        top_inet_label = inet_cats[top_inet_idx].lower()
        if top_inet_prob >= 0.35 and any(kw in top_inet_label for kw in NON_SKIN_IMAGENET_KEYWORDS):
            raise ValueError(
                f"Non-skin object or scene detected ('{inet_cats[top_inet_idx]}'). "
                "Please upload a clear close-up photo of the affected skin area only."
            )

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

    # Safe Healthy / No Clear Skin Condition Advisory
    if confidence < 0.40 and quality.get("erythema_std", 99.0) < 1.3:
        safety_advisories.append(
            "No Clear Skin Condition Detected: The image shows minimal visual signs of a skin condition. "
            "If your skin looks normal and you have no symptoms, no concern may be present; "
            "if you notice discomfort, itching, or changes, please consult a doctor."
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
