import streamlit as st
import pandas as pd
import cv2
from ultralytics import YOLO

st.set_page_config(page_title="HPC AI Monitoring Dashboard", layout="wide")
st.title("🚀 Hybrid MPI-OpenMP-CUDA Multi-Stream YOLO11n Monitor")

tab1, tab2 = st.tabs(["📊 Benchmark & Telemetry Results", "🎥 Live AI Stream Preview"])

with tab1:
    st.subheader("Slurm Benchmark Execution Metrics")
    try:
        df = pd.read_csv("results.csv")
        st.dataframe(df, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Throughput Scaling (Total FPS)**")
            st.bar_chart(df.set_index("Streams")["Total_FPS"])
        with col2:
            st.markdown("**Tail Latency ($p95$ Queue Delay in ms)**")
            st.bar_chart(df.set_index("Streams")["p95_Latency_ms"])

        cpu_fps = df[df["Device"] == "CPU"]["Total_FPS"].mean()
        gpu_1_fps = df[(df["Device"] == "CUDA") & (df["Streams"] == 1)]["Total_FPS"].mean()
        if pd.notna(cpu_fps) and pd.notna(gpu_1_fps) and cpu_fps > 0:
            st.metric("Single-Stream GPU Speedup over CPU", f"{gpu_1_fps / cpu_fps:.2f}x")
    except FileNotFoundError:
        st.warning("No results.csv found yet. Run `./run_benchmark.sbatch` first!")

with tab2:
    st.subheader("Real-Time Inference Preview (CUDA)")
    run_live = st.checkbox("Start Live Video Detection")
    frame_placeholder = st.empty()
    if run_live:
        model = YOLO("yolo11n.pt")
        cap = cv2.VideoCapture("sample.mp4")
        while run_live and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            results = model.predict(frame, device="cuda", verbose=False)
            annotated = results[0].plot()
            frame_placeholder.image(annotated, channels="BGR", use_container_width=True)
        cap.release()
