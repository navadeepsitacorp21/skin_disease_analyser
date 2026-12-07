# DermAI — Microservice Deployment & ABP Mobile Integration Guide

## 1. Recommended Architecture (Mobile → ABP → AI Microservice)

Do **not** call this Python microservice directly from the mobile app. Keep the **ABP Framework backend** as the gateway:

```
[Mobile App (Flutter / React Native / MAUI)]
        │  HTTPS + JWT User Auth
        ▼
[ABP Framework .NET Backend]  (Handles auth, user/patient records, audit logs, rate limits)
        │  Internal HTTP + X-API-Key header
        ▼
[DermAI Python Microservice]  (Stateless PyTorch + OpenCV inference on port 5000)
```

Why this pattern is best:
- Your AI service stays **private** (internal network / VPC / private URL) with **no user database** or JWT complexity.
- Mobile app sends image bytes/form-data to **one** ABP endpoint (`POST /api/app/skin-disease/analyze-image`), which ABP exposes automatically from `SkinDiseaseAppService`.
- ABP stores the screening result in your database and returns the DTO to the mobile app.

---

## 2. Deploying the Microservice with Docker (Recommended)

A production `Dockerfile`, `.dockerignore`, and `requirements.txt` are included in the project root.

### Build & Run Locally with Docker
```bash
docker build -t dermai-inference:latest .
docker run -d \
  --name dermai-service \
  -p 5000:5000 \
  -e API_KEY="replace-with-a-strong-secret-key" \
  -e PRELOAD_MODEL=true \
  --restart unless-stopped \
  dermai-inference:latest
```

### Verify the Running Container
```bash
# Health probe (no API key required)
curl http://localhost:5000/health

# Prediction endpoint (with API key)
curl -X POST http://localhost:5000/api/skin/predict \
  -H "X-API-Key: replace-with-a-strong-secret-key" \
  -F "file=@test_images/test_1_atopic_dermatitis.jpg"
```

---

## 3. Cloud / Server Hosting Options

| Hosting Option | Best For | Memory Needed | Notes |
| :--- | :--- | :---: | :--- |
| **Azure Container Apps / AWS ECS / GCP Cloud Run** | Managed auto-scaling | **2 GB RAM** (1 vCPU) | Set `PORT=5000`, `PRELOAD_MODEL=true`, `API_KEY=<secret>`. |
| **Linux VM / VPS (Ubuntu + Docker)** | Co-located with ABP backend | **2 GB+ RAM** | Run container on internal Docker network (`http://dermai-service:5000`). |
| **Windows Server / IIS Reverse Proxy** | Same Windows server as ABP | **2 GB+ RAM** | Run `uvicorn api:app --host 0.0.0.0 --port 5000 --workers 1`. |

> **Important:** Always run with `--workers 1` (or 2 max if RAM >= 4 GB) because each worker loads its own copy of PyTorch + EfficientNet-B0 (~350–500 MB RAM per worker).

---

## 4. ABP Framework (.NET) Integration Steps

### Step 1: Copy Integration Files
From `abp_integration/`:
- Copy `SkinDiseaseDtos.cs` and `ISkinDiseaseAppService.cs` into your ABP **`.Application.Contracts`** project.
- Copy `SkinDiseaseAppService.cs` into your ABP **`.Application`** project.
*(Update `namespace YourProjectName.SkinDiseases` to match your ABP solution namespace.)*

### Step 2: Register `HttpClient` in your ABP Module (`YourProjectNameApplicationModule.cs`)
```csharp
public override void ConfigureServices(ServiceConfigurationContext context)
{
    context.Services.AddHttpClient("SkinDiseaseAiClient", client =>
    {
        client.Timeout = TimeSpan.FromSeconds(30);
    });
}
```

### Step 3: Add Microservice URL & API Key to `appsettings.json`
```json
"SkinDiseaseAiService": {
  "BaseUrl": "https://your-ai-microservice-url",
  "ApiKey": "replace-with-a-strong-secret-key"
}
```

### Step 4: Mobile App Endpoint
Because `SkinDiseaseAppService` inherits from ABP's `ApplicationService` and implements `ISkinDiseaseAppService`, ABP's Auto API Controller automatically exposes:
- **`POST /api/app/skin-disease/analyze-image`**

Mobile teams can call that ABP endpoint with the user's normal ABP Bearer token, and ABP handles forwarding the image to the Python microservice, validating `X-API-Key`, and returning the strongly-typed `SkinAnalysisResultDto` JSON.
