import os
import starlette.routing

# Compatibility patch for Starlette >= 0.45 where on_startup/on_shutdown were removed from Router.__init__
_orig_router_init = starlette.routing.Router.__init__
def _patched_router_init(self, *args, **kwargs):
    kwargs.pop("on_startup", None)
    kwargs.pop("on_shutdown", None)
    return _orig_router_init(self, *args, **kwargs)
starlette.routing.Router.__init__ = _patched_router_init

import hmac
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Header, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from model_engine import load_model, predict_image, CLASSES, DISEASE_INFO

# Maximum upload size: 15 MB
MAX_FILE_SIZE = 15 * 1024 * 1024

# Optional service-to-service API Key (set API_KEY env var in production)
SERVICE_API_KEY = os.getenv("API_KEY", "").strip()


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")):
    if SERVICE_API_KEY:
        if not x_api_key or not hmac.compare_digest(x_api_key, SERVICE_API_KEY):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header."
            )

# Global device and model
device = "cpu"
model = None


def get_model():
    global model
    if model is None:
        print("Loading EfficientNet-B0 model weights...")
        model = load_model(device=device)
        print("Model loaded successfully!")
    return model


app = FastAPI(
    title="DermAI Skin Disease Screening API",
    description="EfficientNet-B0 inference service and clinical screening assistant.",
    version="1.1.0"
)
# Compatibility patch for Starlette >= 1.10 where build_middleware_stack reads self.max_body_size
if not hasattr(app, "max_body_size"):
    app.max_body_size = None

# Enable CORS for frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Toggle serving the web UI (set SERVE_UI=false in backend-only microservice deployments)
SERVE_UI = os.getenv("SERVE_UI", "true").lower() == "true"

# Static directory
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if SERVE_UI and os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# Pydantic Schemas for API Documentation
class ClassScore(BaseModel):
    class_name: str
    probability: float
    percentage: str


class DiseaseCategoryInfo(BaseModel):
    name: str
    urgency: str
    description: str


class ImageQualityReport(BaseModel):
    is_acceptable: bool
    width: int
    height: int
    sharpness_score: float
    sharpness_rating: str
    mean_luminance: float
    lighting_rating: str
    skin_presence_pct: float
    skin_detected: bool
    warnings: List[str] = []


class DifferentialItem(BaseModel):
    rank: int
    condition: str
    probability: float
    percentage: str


class SkinPredictionResponse(BaseModel):
    predicted_disease: str = Field(..., description="Top predicted skin condition")
    confidence: float = Field(..., description="Model softmax confidence between 0 and 1")
    confidence_percentage: str = Field(..., description="Formatted percentage string")
    confidence_status: str = Field(..., description="Confidence status (High, Moderate, or Low/Ambiguous)")
    urgency: str = Field(..., description="Clinical urgency rating: Routine, Moderate, or High")
    description: str = Field(..., description="Description of the skin condition")
    clinical_guidance: str = Field(..., description="Basic clinical guidance and recommended action")
    disclaimer: str = Field(..., description="Standard medical disclaimer")
    image_quality: ImageQualityReport = Field(..., description="Detailed image quality metrics and warnings")
    is_ambiguous_differential: bool = Field(..., description="True if top predictions have close probabilities (<8% difference)")
    differential_diagnosis: List[DifferentialItem] = Field(..., description="Top 3 differential conditions ranked")
    safety_advisories: List[str] = Field(default=[], description="List of clinical and quality safety warnings")
    all_predictions: List[ClassScore] = Field(..., description="Ranked probability breakdown across all clinical screening classes")


class HealthStatus(BaseModel):
    status: str
    model_loaded: bool
    supported_classes: List[str]


@app.get("/", include_in_schema=False)
def serve_ui():
    if SERVE_UI:
        index_path = os.path.join(STATIC_DIR, "index.html")
        if os.path.exists(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read())
    return JSONResponse(content={
        "service": "DermAI Skin Disease Screening API",
        "status": "running",
        "docs": "/docs",
        "health": "/health"
    })


@app.get("/health", response_model=HealthStatus, tags=["System"])
@app.get("/api/health", response_model=HealthStatus, include_in_schema=False)
def health_check():
    m = get_model()
    return {
        "status": "healthy",
        "model_loaded": m is not None,
        "supported_classes": CLASSES
    }


@app.get("/api/skin/diseases", response_model=Dict[str, List[DiseaseCategoryInfo]], tags=["Metadata"], dependencies=[Depends(verify_api_key)])
def get_supported_diseases():
    return {
        "classes": [
            {
                "name": name,
                "urgency": DISEASE_INFO.get(name, {}).get("urgency", "Routine"),
                "description": DISEASE_INFO.get(name, {}).get("description", "")
            }
            for name in CLASSES
        ]
    }


@app.post(
    "/api/skin/predict",
    response_model=SkinPredictionResponse,
    summary="Screen a skin image",
    description="Uploads a JPEG, PNG, or WEBP photo of a skin lesion or rash and returns ranked classification predictions.",
    tags=["Inference"],
    dependencies=[Depends(verify_api_key)]
)
async def predict_skin_disease(file: UploadFile = File(...)):
    # Validate content type header if present
    content_type = file.content_type or ""
    if content_type and not (content_type.startswith("image/") or content_type == "application/octet-stream"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be a valid image (JPEG, PNG, or WEBP)."
        )

    # Read and check file size
    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded image file is empty."
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image file exceeds maximum allowed size of {MAX_FILE_SIZE // (1024 * 1024)}MB."
        )

    try:
        m = get_model()
        prediction = predict_image(m, contents, device=device)
        return prediction
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err)
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}"
        )


if os.getenv("PRELOAD_MODEL", "false").lower() == "true":
    get_model()

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    reload = os.getenv("RELOAD", "true").lower() == "true"
    uvicorn.run("api:app", host=host, port=port, reload=reload)
