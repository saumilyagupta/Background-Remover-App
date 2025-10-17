(function(){
  // Client-side UNet inference using ONNX Runtime Web
  // Assumes an ONNX model hosted under /static/model/unet.onnx (optional)

  const ort = window.ort;
  const MODEL_URLS = ['/static/model/unet.int8.onnx', '/static/model/unet.onnx'];
  const TARGET_SIZE = 256;

  async function fileToImageBitmap(file){
    const blobUrl = URL.createObjectURL(file);
    const img = await createImageBitmap(await (await fetch(blobUrl)).blob());
    URL.revokeObjectURL(blobUrl);
    return img;
  }

  async function urlToImage(url){
    return new Promise((resolve, reject)=>{
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = ()=> resolve(img);
      img.onerror = reject;
      img.src = url;
    });
  }

  function resizeToCanvas(image){
    const canvas = document.createElement('canvas');
    canvas.width = TARGET_SIZE;
    canvas.height = TARGET_SIZE;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(image, 0, 0, TARGET_SIZE, TARGET_SIZE);
    return canvas;
  }

  function imageDataToCHWFloat32(imageData){
    const { data, width, height } = imageData;
    const out = new Float32Array(1 * 3 * width * height);
    const stride = width * height;
    for(let y=0; y<height; y++){
      for(let x=0; x<width; x++){
        const i = (y * width + x) * 4;
        const r = data[i] / 255;
        const g = data[i+1] / 255;
        const b = data[i+2] / 255;
        const idx = y * width + x;
        out[0 * stride + idx] = r;
        out[1 * stride + idx] = g;
        out[2 * stride + idx] = b;
      }
    }
    return out;
  }

  function composeForeground(sourceCanvas, maskCanvas, backgroundCanvas){
    const w = TARGET_SIZE, h = TARGET_SIZE;
    const outCanvas = document.createElement('canvas');
    outCanvas.width = w; outCanvas.height = h;
    const outCtx = outCanvas.getContext('2d');

    const srcCtx = sourceCanvas.getContext('2d');
    const bgCtx = backgroundCanvas.getContext('2d');
    const mCtx = maskCanvas.getContext('2d');

    const srcData = srcCtx.getImageData(0,0,w,h);
    const bgData = bgCtx.getImageData(0,0,w,h);
    const mData = mCtx.getImageData(0,0,w,h);

    const outData = outCtx.createImageData(w,h);
    for(let i=0;i<w*h;i++){
      const a = mData.data[i*4] / 255; // use red channel as mask
      outData.data[i*4+0] = Math.round(srcData.data[i*4+0] * a + bgData.data[i*4+0] * (1-a));
      outData.data[i*4+1] = Math.round(srcData.data[i*4+1] * a + bgData.data[i*4+1] * (1-a));
      outData.data[i*4+2] = Math.round(srcData.data[i*4+2] * a + bgData.data[i*4+2] * (1-a));
      outData.data[i*4+3] = 255;
    }
    outCtx.putImageData(outData, 0, 0);
    return outCanvas;
  }

  async function ensureSession(){
    if(window.__unetSession) return window.__unetSession;
    const providers = [];
    // Prefer WebGPU/WebGL when available, fallback to WASM
    if (ort && ort.env && ort.env.webgpu && typeof navigator.gpu !== 'undefined') {
      providers.push('webgpu');
    }
    if (providers.length === 0) {
      providers.push('webgl');
    }
    providers.push('wasm');
    if(ort && ort.env && typeof ort.env.wasm !== 'undefined'){
      ort.env.wasm.numThreads = Math.max(1, navigator.hardwareConcurrency ? Math.min(4, navigator.hardwareConcurrency) : 1);
      ort.env.wasm.simd = true;
    }
    let lastErr;
    for (const url of MODEL_URLS) {
      try {
        const session = await ort.InferenceSession.create(url, { executionProviders: providers });
        window.__unetSession = session;
        return session;
      } catch (e) {
        lastErr = e;
        console.warn('Failed to load model', url, e);
      }
    }
    throw lastErr || new Error('Failed to load any ONNX model');
    window.__unetSession = session;
    return session;
  }

  async function predictMaskCHWFloat32(inputCHW){
    const session = await ensureSession();
    const tensor = new ort.Tensor('float32', inputCHW, [1,3,TARGET_SIZE,TARGET_SIZE]);
    const outputs = await session.run({ input: tensor }); // adjust input name as per ONNX model
    const out = outputs[Object.keys(outputs)[0]]; // assume first output
    // out shape [1,1,H,W]; convert to imageData mask using threshold 0.5
    const data = out.data; // Float32Array
    const w = TARGET_SIZE, h = TARGET_SIZE;
    const maskCanvas = document.createElement('canvas');
    maskCanvas.width = w; maskCanvas.height = h;
    const ctx = maskCanvas.getContext('2d');
    const imgData = ctx.createImageData(w,h);
    for(let i=0;i<w*h;i++){
      const v = data[i] > 0.5 ? 255 : 0;
      imgData.data[i*4+0] = v;
      imgData.data[i*4+1] = v;
      imgData.data[i*4+2] = v;
      imgData.data[i*4+3] = 255;
    }
    ctx.putImageData(imgData,0,0);
    return maskCanvas;
  }

  async function processImage(sourceFile, background){
    const srcImage = await fileToImageBitmap(sourceFile);
    const srcCanvas = resizeToCanvas(srcImage);

    let bgImage;
    if(typeof background === 'string'){
      bgImage = await urlToImage(background);
    } else {
      bgImage = await fileToImageBitmap(background);
    }
    const bgCanvas = resizeToCanvas(bgImage);

    const ctx = srcCanvas.getContext('2d');
    const imgData = ctx.getImageData(0,0,TARGET_SIZE,TARGET_SIZE);
    const chw = imageDataToCHWFloat32(imgData);
    const maskCanvas = await predictMaskCHWFloat32(chw);

    const outCanvas = composeForeground(srcCanvas, maskCanvas, bgCanvas);
    return outCanvas.toDataURL('image/png');
  }

  window.clientUnet = { processImage };
})();
