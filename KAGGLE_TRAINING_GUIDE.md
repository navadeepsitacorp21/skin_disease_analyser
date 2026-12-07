# 🏥 DermAI: Real-Time 10-Class Training Guide (Kaggle Cloud)

This guide walks you through training the **10-Class Indian Clinical Dermatology** model on Kaggle's free **2× Tesla T4 GPUs** (~10–12 minutes total).

---

## 📋 The 10 Target Conditions
1. **Tinea / Fungal infections (Ringworm)** *(Top priority for India)*
2. **Eczema / Atopic dermatitis**
3. **Contact dermatitis (Allergic & Irritant)**
4. **Acne vulgaris & Rosacea**
5. **Folliculitis & Bacterial skin infections**
6. **Psoriasis & Lichen Planus**
7. **Scabies & Parasitic infestations**
8. **Urticaria & Allergic wheals (Hives)**
9. **Pigmentary disorders (Melasma & Vitiligo)**
10. **Lesion — dermoscopic review recommended**

---

## 🚀 Step-by-Step Training Instructions

### Step 1: Create a Kaggle Notebook
1. Open [kaggle.com](https://www.kaggle.com) and log in.
2. Click **Create** (+ button) ➔ **New Notebook**.
3. In the right-hand **Notebook Options** sidebar:
   * **Accelerator:** Select **GPU T4 x 2** (or **GPU P100**).
   * **Internet:** Set to **On** (Important!).

---

### Step 2: Attach the Dataset (1-Click)
In the right-hand panel under **Input**:
1. Click **+ Add Input**.
2. In the search box, type:
   * **`DermNet`** (Select dataset by *Shubham Goel* or *Dermatology Database*)
   * Click the **+** (Add) icon next to it.
3. *(Optional)* If you want to include your local `SkinDisNet` data as well:
   * In Kaggle, click **Upload Dataset**, zip your `SkinDisNet` folder, and upload it as a private dataset.

---

### Step 3: Run the Training Code
1. Open [train_kaggle_derm10.py](file:///c:/Users/A%20Navadeep%20Reddy/Documents/Skin_disease_analyser/train_kaggle_derm10.py) in this workspace.
2. Select all (`Ctrl+A`) and copy (`Ctrl+C`).
3. Paste into the code cell in your Kaggle notebook and press **Shift + Enter** (or click the Run button ▶️).

---

### ⏱️ What Happens During Training (~10–12 Minutes)
* **Dataset Discovery:** Automatically maps folder names and calculates balanced class weights.
* **Smart Augmentation:** Injects ColorJitter, slight blur, random crops, and perspective warps to simulate real smartphone camera conditions on Fitzpatrick IV–VI skin.
* **Epochs 1–25:** Runs with PyTorch Mixed Precision (`torch.amp`).
* **Saves the Winner:** Automatically saves the checkpoint with the highest **Validation Macro F1**.
* **Outputs Generated in `/kaggle/working`:**
  1. `best_model_10class.pth` (~16 MB)
  2. `best_model_10class.onnx` (for .NET C# runtime)
  3. `confusion_matrix.png` (high-res evaluation chart)

---

### Step 4: Download and Deploy Locally
1. In Kaggle, look at the right-side panel under **Output** (`/kaggle/working`).
2. Click the three dots `...` next to **`best_model_10class.pth`** and click **Download**.
3. Move the downloaded file into your local project folder:
   `c:\Users\A Navadeep Reddy\Documents\Skin_disease_analyser\`
4. Rename it to `best_model.pth` (or keep it as `best_model_10class.pth`).

That's it! Your local FastAPI service, ABP backend, and Web UI will instantly run clinical-grade inference on all 10 conditions!
