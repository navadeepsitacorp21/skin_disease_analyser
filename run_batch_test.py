import os
from PIL import Image
from model_engine import load_model, predict_image, DISEASE_INFO

test_dir = 'test_images'
files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
files.sort()

print("=" * 80)
print(f"DERMAI BATCH INFERENCE EVALUATION REPORT ({len(files)} Clinical Skin Images)")
print("=" * 80)

model = load_model()

results_summary = []

for idx, fname in enumerate(files, 1):
    fpath = os.path.join(test_dir, fname)
    with open(fpath, 'rb') as f:
        img_bytes = f.read()

    img = Image.open(fpath)
    w, h = img.size

    # Model inference
    res = predict_image(model, img_bytes)
    q = res['image_quality']
    
    results_summary.append({
        'index': idx,
        'filename': fname,
        'dimensions': f"{w}x{h}",
        'size_kb': len(img_bytes) // 1024,
        'top_prediction': res['predicted_disease'],
        'confidence': res['confidence_percentage'],
        'confidence_status': res['confidence_status'],
        'urgency': res['urgency'],
        'safety_advisories': res['safety_advisories']
    })

    print(f"\n[Test Image {idx}/{len(files)}] {fname}")
    print(f"  • Image Dimensions : {w}x{h} px ({len(img_bytes)//1024} KB)")
    print(f"  • Image Quality    : Sharpness={q['sharpness_rating']} ({q['sharpness_score']}), Lighting={q['lighting_rating']} (Lum: {q['mean_luminance']})")
    print(f"  • Top Diagnosis    : {res['predicted_disease']}")
    print(f"  • Model Certainty  : {res['confidence_percentage']} ({res['confidence_status']})")
    print(f"  • Urgency Rating   : {res['urgency']}")
    
    print("  • Top 3 Differential Diagnosis:")
    for diff in res['differential_diagnosis']:
        print(f"    #{diff['rank']} {diff['condition']:<42} : {diff['percentage']}")
        
    if res['safety_advisories']:
        print("  • Clinical Safety Advisories:")
        for adv in res['safety_advisories']:
            print(f"    ⚠️  {adv}")
            
    print("  • Class Probability Distribution:")
    for item in res['all_predictions']:
        bar = "█" * int(item['probability'] * 24)
        print(f"    - {item['class_name']:<40} : {item['percentage']:>6}  {bar}")

print("\n" + "=" * 80)
print("BATCH EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 80)
