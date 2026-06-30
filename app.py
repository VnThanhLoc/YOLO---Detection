import streamlit as st
import cv2
import tempfile
import requests
import base64
import numpy as np

st.set_page_config(
    page_title="Traffic Monitor",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600;700&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0B1120;
    color: #C8D8E8;
}

.stApp {
    background-color: #0B1120;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #0E1828 !important;
    border-right: 1px solid #1E3050;
}

[data-testid="stSidebar"] * {
    color: #C8D8E8 !important;
}

/* ── Header ── */
.dash-header {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 28px 0 20px 0;
    border-bottom: 1px solid #1E3050;
    margin-bottom: 24px;
}

.dash-header h1 {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.5rem;
    font-weight: 700;
    color: #E8F4FF;
    letter-spacing: 0.04em;
    margin: 0;
}

.dash-header .sub {
    font-family: 'Inter', sans-serif;
    font-size: 0.72rem;
    color: #8899AA;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 2px;
}

/* ── Live badge ── */
.live-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: #0E2A1A;
    border: 1px solid #1A5C30;
    border-radius: 20px;
    padding: 4px 12px 4px 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    color: #22DD66;
    letter-spacing: 0.1em;
    margin-left: auto;
}

.live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #22DD66;
    animation: pulse 1.4s ease-in-out infinite;
    display: inline-block;
}

@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%       { opacity: 0.4; transform: scale(0.75); }
}

/* ── Stat cards ── */
.stat-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-top: 20px;
}

.stat-card {
    background: #1E2D4A;
    border: 1px solid #253A5E;
    border-radius: 10px;
    padding: 20px 24px;
    position: relative;
    overflow: hidden;
}

.stat-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: var(--accent, #00D4FF);
}

.stat-card.amber::before { --accent: #F5A623; }

.stat-label {
    font-family: 'Inter', sans-serif;
    font-size: 0.68rem;
    font-weight: 500;
    color: #8899AA;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.stat-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.6rem;
    font-weight: 700;
    color: #00D4FF;
    line-height: 1;
}

.stat-card.amber .stat-value { color: #F5A623; }

.stat-icon {
    position: absolute;
    right: 18px;
    top: 50%;
    transform: translateY(-40%);
    font-size: 2.2rem;
    opacity: 0.12;
}

/* ── Video frame ── */
[data-testid="stImage"] img {
    border-radius: 8px;
    border: 1px solid #1E3050;
    width: 100%;
}

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    background: #1E2D4A;
    border: 1px dashed #253A5E;
    border-radius: 10px;
    padding: 8px;
}

/* ── Slider ── */
[data-testid="stSlider"] > div > div {
    background: #253A5E;
}
[data-testid="stSlider"] > div > div > div {
    background: #00D4FF !important;
}

/* ── Error / info ── */
.stAlert {
    background: #1E2D4A !important;
    border-color: #253A5E !important;
    color: #C8D8E8 !important;
    border-radius: 8px !important;
}

/* ── Section label ── */
.section-label {
    font-family: 'Inter', sans-serif;
    font-size: 0.68rem;
    font-weight: 500;
    color: #8899AA;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 10px;
    margin-top: 24px;
    border-bottom: 1px solid #1E3050;
    padding-bottom: 6px;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0B1120; }
::-webkit-scrollbar-thumb { background: #253A5E; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="dash-header">
    <div>
        <div class="dash-header h1" style="font-family:'JetBrains Mono',monospace;font-size:1.5rem;font-weight:700;color:#E8F4FF;letter-spacing:.04em;">
            🚦 TRAFFIC MONITOR
        </div>
        <div class="sub" style="font-family:Inter,sans-serif;font-size:.72rem;color:#8899AA;letter-spacing:.12em;text-transform:uppercase;margin-top:4px;">
            Highway Detection System · YOLOv8
        </div>
    </div>
    <div class="live-badge">
        <span class="live-dot"></span>READY
    </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-label">Video Input</div>', unsafe_allow_html=True)
    uploaded_video = st.file_uploader(
        "Upload traffic footage",
        type=["mp4", "avi", "mov"],
        label_visibility="collapsed",
    )

    st.markdown('<div class="section-label">Detection Settings</div>', unsafe_allow_html=True)
    confidence = st.slider(
        "Confidence Threshold",
        0.0, 1.0, 0.3, 0.05,
        help="Minimum confidence score for a detection to be counted."
    )

    st.markdown('<div class="section-label">Playback</div>', unsafe_allow_html=True)
    frame_skip = st.slider(
        "Process every N frames",
        1, 15, 5, 1,
        help="Higher = faster playback, fewer detections."
    )

    st.markdown("""
    <div style="margin-top:32px;padding:14px;background:#0B1120;border-radius:8px;border:1px solid #1E3050;">
        <div style="font-size:.65rem;color:#8899AA;letter-spacing:.1em;text-transform:uppercase;margin-bottom:6px;">System</div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:.75rem;color:#22DD66;">● API endpoint reachable</div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:.75rem;color:#8899AA;margin-top:4px;">Model: best.pt</div>
    </div>
    """, unsafe_allow_html=True)

# ── Main layout ───────────────────────────────────────────────────────────────
video_col, stats_col = st.columns([3, 1.1], gap="large")

with video_col:
    st.markdown('<div class="section-label">Live Feed</div>', unsafe_allow_html=True)
    frame_window = st.image([], use_container_width=True)

with stats_col:
    st.markdown('<div class="section-label">Detection Counts</div>', unsafe_allow_html=True)
    stats_placeholder = st.empty()

    # Initial zero-state cards
    stats_placeholder.markdown("""
    <div class="stat-row">
        <div class="stat-card">
            <div class="stat-label">Cars</div>
            <div class="stat-value">—</div>
            <div class="stat-icon">🚗</div>
        </div>
        <div class="stat-card amber">
            <div class="stat-label">Minivans</div>
            <div class="stat-value">—</div>
            <div class="stat-icon">🚐</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Processing ────────────────────────────────────────────────────────────────
if uploaded_video is not None:

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_file.write(uploaded_video.read())
    temp_file.close()

    cap = cv2.VideoCapture(temp_file.name)
    frame_count = 0
    status = st.empty()

    # Flip badge to LIVE
    st.markdown("""
    <script>
    document.querySelector('.live-badge') && (document.querySelector('.live-badge').innerHTML =
        '<span class="live-dot"></span>LIVE');
    </script>
    """, unsafe_allow_html=True)

    while cap.isOpened():

        success, frame = cap.read()
        if not success:
            break

        frame_count += 1
        if frame_count % frame_skip != 0:
            continue

        frame = cv2.resize(frame, (854, 480))
        success_encode, buffer = cv2.imencode(".jpg", frame)
        if not success_encode:
            continue

        try:
            response = requests.post(
                "http://127.0.0.1:8000/detect",
                files={"file": ("frame.jpg", buffer.tobytes(), "image/jpeg")},
                params={"conf": confidence},
                timeout=30,
            )

            if response.status_code != 200:
                status.error(f"API Error: {response.status_code}")
                break

            data = response.json()
            car_count     = data["cars"]
            minivan_count = data["minivans"]
            annotated_b64 = data.get("annotated")

            # Prefer the server-annotated frame; fall back to raw frame
            if annotated_b64:
                jpg_bytes      = base64.b64decode(annotated_b64)
                nparr          = np.frombuffer(jpg_bytes, np.uint8)
                annotated_frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                frame_window.image(annotated_frame, channels="BGR", use_container_width=True)
            else:
                frame_window.image(frame, channels="BGR", use_container_width=True)

            stats_placeholder.markdown(f"""
            <div class="stat-row">
                <div class="stat-card">
                    <div class="stat-label">Cars</div>
                    <div class="stat-value">{car_count:02d}</div>
                    <div class="stat-icon">🚗</div>
                </div>
                <div class="stat-card amber">
                    <div class="stat-label">Minivans</div>
                    <div class="stat-value">{minivan_count:02d}</div>
                    <div class="stat-icon">🚐</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            status.error(f"Connection Error: {e}")
            break

    cap.release()
    status.success("✓ Processing complete")