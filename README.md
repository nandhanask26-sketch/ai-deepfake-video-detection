# AI Deepfake Video Detection

A single-page **Streamlit** web application for classifying face-cropped video clips as **Real** or **Fake** using a **ResNeXt-50 + LSTM** deep learning pipeline in PyTorch.

> **Disclaimer:** This is an experimental classifier built for educational and demonstration purposes. Its predictions are not forensic proof and should not be treated as definitive evidence of authenticity or manipulation.

---

## Project Overview

The application loads a pretrained PyTorch checkpoint (`deepfake_detector_best.pth`), extracts up to 150 frames from an uploaded video clip, computes spatial features per frame with ResNeXt-50, models temporal dynamics across frames with an LSTM, and outputs Real/Fake confidence scores along with sampled frames from the analyzed sequence.

---

## Model Architecture

The model (`DeepfakeDetector` in [app.py](app.py)) combines spatial and temporal modeling:

1. **Frame Preprocessing:**
   - Reads up to the first `150` consecutive frames using OpenCV (`cv2.VideoCapture`).
   - Resizes each frame to `112 × 112` pixels and converts BGR to RGB.
   - Pads shorter clips by repeating the last readable frame.
   - Scales pixel values to `[0, 1]` with input tensor shape `(batch, 150, 3, 112, 112)`.
2. **Spatial Feature Extractor:**
   - `torchvision.models.resnext50_32x4d` with its final classification layer removed (`list(resnext.children())[:-1]`), producing a **2,048-dimensional** feature vector per frame.
3. **Temporal Sequence Model:**
   - Single-layer `torch.nn.LSTM` (`input_size=2048`, `hidden_size=2048`, `num_layers=1`, `batch_first=True`) over the 150-frame sequence.
4. **Classification Head:**
   - `AdaptiveAvgPool1d(1)` across time → `Dropout(0.4)` → `LeakyReLU` → `Linear(2048, 2)` (`0 = Real`, `1 = Fake`).
   - Softmax is applied at inference time to display relative class confidence scores.

For the original training workflow and dataset preparation, see [Deepfake_Detection_Development.ipynb](Deepfake_Detection_Development.ipynb).

---

## Technologies Used

- **Language:** Python 3.11
- **Deep Learning:** PyTorch (`torch==2.2.1`), TorchVision (`torchvision==0.17.1`)
- **Video & Array Processing:** OpenCV (`opencv-python-headless==4.9.0.80`), NumPy (`numpy==1.26.0`)
- **Web Interface:** Streamlit (`streamlit==1.44.1`)
- **Model Hosting / Download:** Hugging Face Hub (`huggingface_hub`)

---

## Installation and Execution

### Prerequisites
- **Python 3.11**
- Internet connection on first run (to download the pretrained checkpoint from Hugging Face unless placed locally)

### Windows (PowerShell)
```powershell
cd Deepfake_Detection
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### macOS / Linux
```bash
cd Deepfake_Detection
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The application opens at `http://localhost:8501`.

---

## How to Use the Application

1. Launch the app and open `http://localhost:8501` in your browser.
2. Upload a video clip in **MP4**, **AVI**, **MOV**, or **MKV** format (up to 200 MB, configured in [.streamlit/config.toml](.streamlit/config.toml)).
   - For meaningful predictions with the existing checkpoint, use **face-cropped** clips (for example, clips from the Kaggle [DeepFake Detection Cropped Dataset](https://www.kaggle.com/datasets/ucimachinelearning/deep-fake-detection-cropped-dataset)).
3. Click **Analyze Video**.
4. Review the **Real / Fake** prediction, confidence scores, processing time, hardware device (`CPU` or `CUDA`), and the 4 sampled frames from the 150-frame window.

---

## Model Weights Download

Large `.pth` files are excluded from Git via [.gitignore](.gitignore).

- **Automatic download (default):** The first time you click **Analyze Video**, `resolve_model_path()` in [app.py](app.py) automatically downloads `deepfake_detector_best.pth` (~216 MB) from the public Hugging Face repository [`VinayYadav2004/deepfake-detector`](https://huggingface.co/VinayYadav2004/deepfake-detector) into your local Hugging Face cache.
- **Manual placement (optional):** Download `deepfake_detector_best.pth` from [`VinayYadav2004/deepfake-detector`](https://huggingface.co/VinayYadav2004/deepfake-detector) and place it in the project root directory alongside [app.py](app.py). The app detects and loads the local file automatically.

---

## Limitations

- **Face-cropped input assumption:** The pretrained weights were trained on DFDC-derived face-cropped clips (`112 × 112`). The app does **not** perform automatic face detection or cropping on uncropped, full-scene videos.
- **Fixed temporal window:** Only the first `150` frames are analyzed; later frames are ignored, and clips shorter than `150` frames are padded by repeating the last frame.
- **Generalization:** Performance on unseen datasets, newer deepfake generation techniques, heavy compression, or varying lighting/pose conditions has not been independently established.
- **Confidence scores:** Displayed softmax values indicate relative model scores rather than calibrated probabilities.

---

## Attribution & License

- **Original Repository:** Based on [Vinay04yadav/Deepfake_Detection](https://github.com/Vinay04yadav/Deepfake_Detection).
- **License:** The source code is licensed under the MIT License — see [LICENSE.txt](LICENSE.txt) (`Copyright (c) 2026 Vinay Yadav`). Model weights (`deepfake_detector_best.pth`) and third-party datasets remain subject to their respective rights and terms.
