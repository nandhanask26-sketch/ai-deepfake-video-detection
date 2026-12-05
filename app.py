from pathlib import Path
import os
import tempfile
import time

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from huggingface_hub import hf_hub_download


st.set_page_config(
    page_title="AI Deepfake Video Detection",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "deepfake_detector_best.pth"
MODEL_REPO_ID = "VinayYadav2004/deepfake-detector"
MODEL_FILENAME = "deepfake_detector_best.pth"
FRAME_COUNT = 150
IMG_SIZE = (112, 112)


class DeepfakeDetector(nn.Module):
    """ResNeXt frame features followed by an LSTM video classifier."""

    def __init__(self, num_classes=2, lstm_hidden_size=2048, num_lstm_layers=1, lstm_dropout=0.4):
        super().__init__()
        resnext = models.resnext50_32x4d(weights=None)
        self.resnext_features = nn.Sequential(*list(resnext.children())[:-1])
        self.lstm = nn.LSTM(
            input_size=2048,
            hidden_size=lstm_hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=lstm_dropout if num_lstm_layers > 1 else 0,
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(lstm_dropout)
        self.relu = nn.LeakyReLU()
        self.fc = nn.Linear(lstm_hidden_size, num_classes)

    def forward(self, x):
        batch_size, sequence_length, channels, height, width = x.shape
        frames = x.reshape(batch_size * sequence_length, channels, height, width)
        features = self.resnext_features(frames).reshape(batch_size, sequence_length, -1)
        sequence, _ = self.lstm(features)
        pooled = self.pool(sequence.permute(0, 2, 1)).squeeze(-1)
        return self.fc(self.relu(self.dropout(pooled)))


def extract_frames(video_path, frame_count=FRAME_COUNT, img_size=IMG_SIZE):
    """Read the first frames, resize to the training shape, and pad short clips."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return None

    frames = []
    try:
        while len(frames) < frame_count:
            ok, frame = capture.read()
            if not ok:
                break
            resized = cv2.resize(frame, (img_size[1], img_size[0]))
            frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()

    if not frames:
        return None
    if len(frames) < frame_count:
        frames.extend([frames[-1]] * (frame_count - len(frames)))
    return np.asarray(frames, dtype=np.float32)


@st.cache_resource(show_spinner=False)
def load_model(model_path, device_name):
    model = DeepfakeDetector()
    state = torch.load(model_path, map_location=device_name)
    model.load_state_dict(state)
    model.to(device_name)
    model.eval()
    return model


@st.cache_resource(show_spinner=False)
def resolve_model_path():
    """Use a local checkpoint when present; otherwise fetch the public HF file."""
    if MODEL_PATH.is_file():
        return str(MODEL_PATH)
    return hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME,
    )


def predict_video(video_path, model, device):
    frames = extract_frames(video_path)
    if frames is None:
        raise ValueError("This file could not be decoded as a video. Try another MP4, AVI, MOV, or MKV file.")

    display_frames = [frames[i].astype(np.uint8) for i in np.linspace(0, FRAME_COUNT - 1, 4, dtype=int)]
    sequence = torch.from_numpy(frames / 255.0).permute(0, 3, 1, 2).unsqueeze(0).to(device)
    with torch.inference_mode():
        scores = torch.softmax(model(sequence), dim=1)[0].cpu().numpy()
    label = "Fake" if int(np.argmax(scores)) == 1 else "Real"
    return label, float(scores[0]), float(scores[1]), display_frames


st.markdown(
    """
    <style>
      [data-testid="stHeader"] { display: none; }
      [data-testid="stSidebar"] { display: none; }
      .block-container { max-width: 1020px; padding: 2rem 2rem 3rem; }
      .app-subtitle { color: #536b70; font-size: 1.02rem; margin-top: -0.5rem; margin-bottom: 1.25rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AI Deepfake Video Detection")
st.markdown(
    '<p class="app-subtitle">Upload a face-cropped video clip to classify it as Real or Fake using a ResNeXt-50 + LSTM model.</p>',
    unsafe_allow_html=True,
)

if MODEL_PATH.is_file():
    st.caption(f"Model checkpoint: local `{MODEL_FILENAME}`")
else:
    st.caption(f"Model checkpoint: downloads `{MODEL_FILENAME}` from Hugging Face (`{MODEL_REPO_ID}`) on first run.")

upload_col, info_col = st.columns([1.15, 0.85], gap="large")

with upload_col:
    uploaded_file = st.file_uploader(
        "Upload a video clip",
        type=["mp4", "avi", "mov", "mkv"],
        help="Supported formats: MP4, AVI, MOV, and MKV.",
        key="video_upload",
    )

    if uploaded_file is not None:
        file_key = (uploaded_file.name, uploaded_file.size)
        if st.session_state.get("analysis_file_key") != file_key:
            st.session_state.analysis_result = None
            st.session_state.analysis_error = None

        st.video(uploaded_file.getvalue())
        st.caption(f"{uploaded_file.name} ({uploaded_file.size / (1024 * 1024):.1f} MB)")

        if st.button("Analyze Video", type="primary", use_container_width=True):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as temp_file:
                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                with st.spinner("Loading model and analyzing video frames..."):
                    started = time.perf_counter()
                    model_path = resolve_model_path()
                    model = load_model(model_path, str(device))
                    label, real_score, fake_score, sample_frames = predict_video(temp_path, model, device)
                    elapsed = time.perf_counter() - started

                st.session_state.analysis_file_key = file_key
                st.session_state.analysis_result = {
                    "label": label,
                    "real_score": real_score,
                    "fake_score": fake_score,
                    "sample_frames": sample_frames,
                    "elapsed": elapsed,
                    "device": device.type.upper(),
                }
                st.session_state.analysis_error = None
            except Exception as error:
                st.session_state.analysis_file_key = file_key
                st.session_state.analysis_result = None
                st.session_state.analysis_error = str(error)
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)
    else:
        st.session_state.analysis_file_key = None
        st.session_state.analysis_result = None
        st.session_state.analysis_error = None

with info_col:
    st.subheader("How analysis works")
    st.markdown(
        f"""
        - Reads up to the first **{FRAME_COUNT} frames** and resizes each frame to **{IMG_SIZE[0]} × {IMG_SIZE[1]}** RGB.
        - Extracts **2,048-D** spatial features per frame with **ResNeXt-50** and models temporal patterns with an **LSTM**.
        - Returns **Real** and **Fake** softmax confidence scores alongside 4 sampled frames.
        """
    )
    st.info(
        "This model was trained on face-cropped DFDC-derived clips and does not run face detection on arbitrary footage. "
        "Treat predictions as experimental signals, not forensic proof."
    )

if uploaded_file is not None and st.session_state.get("analysis_error"):
    st.error(f"Analysis failed: {st.session_state.analysis_error}")

result = st.session_state.get("analysis_result")
if result and uploaded_file is not None and st.session_state.get("analysis_file_key") == (uploaded_file.name, uploaded_file.size):
    st.divider()
    st.subheader("Analysis Result")

    result_col, scores_col = st.columns([0.85, 1.15], gap="large")
    with result_col:
        if result["label"] == "Fake":
            st.error("Prediction: **Fake**")
        else:
            st.success("Prediction: **Real**")

        metric_col_1, metric_col_2 = st.columns(2)
        with metric_col_1:
            st.metric("Processing time", f"{result['elapsed']:.1f} s")
        with metric_col_2:
            st.metric("Device", result["device"])

    with scores_col:
        st.markdown("**Confidence Scores**")
        st.markdown(f"Real: **{result['real_score']:.1%}**")
        st.progress(result["real_score"])
        st.markdown(f"Fake: **{result['fake_score']:.1%}**")
        st.progress(result["fake_score"])
        st.caption("Softmax scores reflect relative class confidence, not calibrated probabilities.")

    st.markdown("**Sampled Frames from Analyzed Sequence**")
    frame_columns = st.columns(4)
    frame_numbers = np.linspace(1, FRAME_COUNT, 4, dtype=int)
    for col, frame, frame_number in zip(frame_columns, result["sample_frames"], frame_numbers):
        with col:
            st.image(frame, caption=f"Frame {frame_number}", use_container_width=True)
