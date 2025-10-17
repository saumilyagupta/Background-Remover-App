from fastapi import FastAPI, File, UploadFile, Request, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import shutil
import os
import uvicorn
from uuid import uuid4

app = FastAPI()

# CORS (allow overriding via env)
allow_origins = os.getenv("CORS_ALLOW_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Set up static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
templates = Jinja2Templates(directory="templates")

# Create uploads directory if not exists
os.makedirs("uploads", exist_ok=True)

# Config
MODEL_PATH = os.getenv("MODEL_PATH", "unet.pth")
ENABLE_SERVER_INFERENCE = os.getenv("ENABLE_SERVER_INFERENCE", "false").lower() == "true"
IMG_SIZE = int(os.getenv("IMG_SIZE", "256"))


@app.on_event("startup")
async def startup_event():
    """Lazily load the model once at startup if enabled."""
    app.state.predictor = None
    if ENABLE_SERVER_INFERENCE and os.path.exists(MODEL_PATH):
        try:
            # Lazy import to avoid heavy dependency if server inference is disabled
            from scripts.predict import Predictor
            app.state.predictor = Predictor(MODEL_PATH)
        except Exception as exc:
            # Keep API alive even if model fails to load; client-side can still work
            print(f"Model failed to load: {exc}")

@app.get("/", response_class=HTMLResponse)
async def serve_frontend(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/healthz")
async def healthz():
    return {
        "status": "ok",
        "server_inference": bool(app.state.predictor is not None),
        "model_path": MODEL_PATH if os.path.exists(MODEL_PATH) else None,
    }

@app.post("/upload/")
async def upload_images(
    source: UploadFile = File(...),
    background: UploadFile = None,  # Make background optional
    background_url: str = Form(None)  # Allow default background selection via URL
):
    if app.state.predictor is None:
        raise HTTPException(status_code=503, detail="Server-side inference disabled or model unavailable. Use client-side inference.")

    # Generate safe filenames
    safe_source_name = f"{uuid4().hex}_{os.path.basename(source.filename)}"
    source_path = os.path.join("uploads", safe_source_name)
    
    # Save the source image
    with open(source_path, "wb") as buffer:
        shutil.copyfileobj(source.file, buffer)

    # Determine background source
    if background:  # Use uploaded background
        safe_bg_name = f"{uuid4().hex}_{os.path.basename(background.filename)}"
        background_path = os.path.join("uploads", safe_bg_name)
        with open(background_path, "wb") as buffer:
            shutil.copyfileobj(background.file, buffer)
    elif background_url:  # Use default background from a provided URL (relative path under uploads)
        background_url = background_url.lstrip("/")
        # Restrict to uploads directory to avoid path traversal
        if not background_url.startswith("uploads/"):
            raise HTTPException(status_code=400, detail="Invalid background path")
        background_path = background_url
    else:
        raise HTTPException(status_code=422, detail="No background provided!")

    # Load images
    source_img = Image.open(source_path).convert("RGB")
    background_img = Image.open(background_path).convert("RGB")

    # Process image using your UNet model
    processed_img = app.state.predictor.background_changed_img(source_img, background_img)
    
    # Convert tensor to PIL Image and save
    output_path = os.path.join("uploads", f"processed_{safe_source_name}")
    output_pil = Image.fromarray((processed_img.squeeze().cpu().numpy().transpose(1, 2, 0) * 255).astype('uint8'))
    output_pil.save(output_path)

    return {"message": "Images uploaded successfully!", "output_path": output_path}

@app.post("/upload_video/")
async def upload_video(
    video: UploadFile = File(...),
    background: UploadFile = None,  # Optional uploaded background for video
    background_url: str = Form(None)  # Or default background URL
):
    if app.state.predictor is None:
        raise HTTPException(status_code=503, detail="Server-side inference disabled or model unavailable. Use client-side inference.")
    safe_video_name = f"{uuid4().hex}_{os.path.basename(video.filename)}"
    video_path = os.path.join("uploads", safe_video_name)
    
    # Save the video file
    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(video.file, buffer)

    # Determine background for video processing
    if background:
        background_path = f"{background.filename}"
        with open(background_path, "wb") as buffer:
            shutil.copyfileobj(background.file, buffer)
    elif background_url:
        background_url = background_url.lstrip("/")
        if not background_url.startswith("uploads/"):
            raise HTTPException(status_code=400, detail="Invalid background path")
        background_path = background_url  # e.g., 'uploads/default/bg.jpg'
    else:
        raise HTTPException(status_code=422, detail="No background provided!")

    # Load the background image as PIL Image
    background_img = Image.open(background_path).convert("RGB")

    # Process the video using your Predictor's video background change method
    output_video_path = os.path.join("uploads", f"processed_{safe_video_name}")
    output_video = app.state.predictor.background_chnage_video(video_path, background_img, output_video_path)

    return {"message": "Video processed successfully!", "output_path": output_video}

if __name__ == "__main__":
    # Dev server only; for production use gunicorn with UvicornWorker
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "2221")), reload=True)
