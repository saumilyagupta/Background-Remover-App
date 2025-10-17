# Background Remover using U-Net

This project implements a background removal system using a U-Net architecture, trained on the P3M-10k dataset. The model is capable of segmenting and removing backgrounds from images.

## Project Overview

The project uses a U-Net architecture, which is a popular convolutional neural network for image segmentation tasks. The model is trained to classify pixels into different classes, effectively separating foreground from background.

## Features

- U-Net architecture implementation
- Training on P3M-10k dataset
- Image segmentation capabilities
- Background removal functionality
- TensorBoard integration for training visualization
- Web interface for easy image processing

## Demo

## Demo

Here are some examples of the background removal results:

| Original Image                                                 | Processed Image (Background Removed)                                      |
| -------------------------------------------------------------- | ------------------------------------------------------------------------- |
| <img src="image/elon.jpg" alt="Original Image 1" width="350"/> | <img src="image/processed_elon.jpg" alt="Processed Image 1" width="350"/> |
| <img src="image/rdj.jpg" alt="Original Image 2" width="350"/>  | <img src="image/processed_rdj.jpg" alt="Processed Image 2" width="350"/>  |

## Requirements

### Core Dependencies

- Python 3.x
- PyTorch
- torchvision
- numpy
- pandas
- matplotlib
- scikit-learn
- PIL (Python Imaging Library)
- tqdm
- kagglehub

### Web Interface Dependencies (app.py)

- Flask
- Flask-WTF
- werkzeug
- opencv-python
- gunicorn (for production deployment)

## Installation

1. Clone the repository:

```bash
git clone https://github.com/saumilyagupta/Background-Remover-App
cd Background-Remover-App
```

2. Install the required packages:

```bash
pip install -r requirements.txt
```

## Dataset

The project uses the P3M-10k dataset, a privacy-preserving portrait matting dataset. You can download it from:

- [Google Drive](https://drive.google.com/file/d/1odzHp2zbQApLm90HH_Cvr5b5OwJVhEQG/view?usp=sharing)
- [Baidu Wangpan](https://pan.baidu.com/s/1aEmEXO5BflSp5hiA-erVBA?pwd=cied) (Password: cied)

## Project Structure

```
.
├── unet_train.py      # Main training script
├── app.py            # Web interface for image processing
├── checkpoints/      # Directory for saved model checkpoints
├── static/          # Static files for web interface
│   ├── css/
│   ├── js/
│   └── uploads/
├── templates/       # HTML templates
├── image/          # Demo images
└── README.md        # This file
```

## Usage

### Training the Model

1. Run the training script:

```bash
python unet_train.py
```

The script will:

- Download and preprocess the P3M-10k dataset
- Train the U-Net model
- Save checkpoints in the `checkpoints` directory
- Log training metrics to TensorBoard

### Web Interface

1. Start the web server:

```bash
python app.py
```

2. Open your browser and navigate to `http://localhost:5000`

3. Upload an image and get the background removed version

### Model Architecture

The U-Net model consists of:

- Contracting path (encoder)
- Bottleneck
- Expanding path (decoder)
- Skip connections

## Training Details

- Batch size: 16
- Learning rate: 0.01
- Number of epochs: 10
- Loss function: Cross Entropy Loss
- Optimizer: Adam

## Results

The trained model can be used to:

- Segment images into different classes
- Remove backgrounds from images
- Generate segmentation masks

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

[Your chosen license]

## Acknowledgments

- U-Net paper authors
- PyTorch community
- P3M-Net team for their dataset and research

---

## Updated Web App (FastAPI + Client-side Inference)

This repository now includes a FastAPI app (`main.py`) that serves the UI and optional API for server-side inference. The default mode is client-side (browser) inference using ONNX Runtime Web, which makes the app cheap to host and faster for users with modern devices.

Key additions:

- Client-side inference via ONNX Runtime Web (`static/inference.js`)
- Optional server-side inference (toggle with `ENABLE_SERVER_INFERENCE=true`)
- Safer file handling and path validation
- Health endpoint at `/healthz`
- Procfile for production (`gunicorn + uvicorn`)
- CI workflow that optionally exports and quantizes the model to ONNX

### Quickstart (Dev)

```
pip install -r requirements.txt
python main.py
```

Open `http://localhost:2221`. In the UI, leave mode as "Browser" to run the model on-device. You can switch to "Server" to use the API if `ENABLE_SERVER_INFERENCE=true`.

Environment variables:

- `MODEL_PATH` (default `unet.pth`)
- `ENABLE_SERVER_INFERENCE` (default `false`)
- `CORS_ALLOW_ORIGINS` (default `*`)
- `PORT` (default `2221`)

### Export to ONNX (for Browser Inference)

```
python scripts/convert_to_onnx.py --weights unet.pth --out static/model/unet.onnx --imgsz 256
python scripts/quantize_onnx.py static/model/unet.onnx static/model/unet.int8.onnx
```

The browser will try to load `unet.int8.onnx` first (faster), then fall back to `unet.onnx`.

### Production Run

```
gunicorn -k uvicorn.workers.UvicornWorker main:app -b 0.0.0.0:${PORT:-2221} --workers 1 --threads 4 --timeout 120
```

### Free Hosting Options

- Render/Railway/Heroku: Use `Procfile`, `runtime.txt`, and `requirements.txt`. Default mode uses browser inference (no GPU needed).
- GitHub Pages/Netlify: Host static files only for pure client-side app by serving `templates/index.html` and everything under `static/` and `uploads/`. No Python server is required if you only need browser inference.

### Performance Tips

- Use the quantized ONNX (`unet.int8.onnx`) for faster load and inference.
- ONNX Runtime Web will pick the best available backend (WebGPU/WebGL/WASM) automatically.
- Keep image size at 256×256 for quick results; retrain/export for larger sizes if needed.
