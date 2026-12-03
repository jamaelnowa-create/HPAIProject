import os
import time
import json
import ctypes
import argparse
import threading
import queue
import cv2
import numpy as np
import pandas as pd
import psutil
from mpi4py import MPI
from ultralytics import YOLO

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except Exception:
    NVML_AVAILABLE = False

lib_omp = ctypes.CDLL("./libpreprocess.so")
lib_omp.parallel_normalize.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_int,
]

class TelemetryMonitor(threading.Thread):
    def __init__(self, interval=0.2):
        super().__init__(daemon=True)
        self.interval = interval
        self.running = True
        self.cpu_samples = []
        self.gpu_util_samples = []
        self.gpu_mem_samples = []

    def run(self):
        handle = pynvml.nvmlDeviceGetHandleByIndex(0) if NVML_AVAILABLE else None
        while self.running:
            self.cpu_samples.append(psutil.cpu_percent(interval=None))
            if handle:
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                self.gpu_util_samples.append(util.gpu)
                self.gpu_mem_samples.append(mem.used / (1024 ** 2))
            time.sleep(self.interval)

    def stop(self):
        self.running = False

def stream_reader(stream_id, video_path, frame_queue, max_frames, omp_threads):
    cap = cv2.VideoCapture(video_path)
    count = 0
    while count < max_frames:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        t_enqueue = time.perf_counter()
        resized = cv2.resize(frame, (640, 640))
        
        flat_src = np.ascontiguousarray(resized, dtype=np.uint8)
        flat_dst = np.empty(flat_src.size, dtype=np.float32)
        lib_omp.parallel_normalize(
            flat_src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            flat_dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            flat_src.size,
            omp_threads
        )
        
        frame_queue.put((stream_id, resized, t_enqueue))
        count += 1
    cap.release()
    frame_queue.put(None) 

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="sample.mp4")
    parser.add_argument("--streams", type=int, default=2)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--device", type=str, default="cuda") 
    parser.add_argument("--omp-threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    streams_per_rank = max(1, args.streams // size)
    if rank == size - 1:
        streams_per_rank += args.streams % size

    model = YOLO("yolo11n.pt")
    frame_queue = queue.Queue(maxsize=64)

    monitor = TelemetryMonitor()
    monitor.start()

    readers = []
    for s in range(streams_per_rank):
        t = threading.Thread(
            target=stream_reader,
            args=(f"R{rank}_S{s}", args.video, frame_queue, args.frames, args.omp_threads)
        )
        t.start()
        readers.append(t)

    finished_streams = 0
    latencies_ms = []
    processed_frames = 0
    batch_frames = []
    batch_timestamps = []

    t_start = time.perf_counter()

    while finished_streams < streams_per_rank:
        item = frame_queue.get()
        if item is None:
            finished_streams += 1
            continue

        _, frame, t_enqueue = item
        batch_frames.append(frame)
        batch_timestamps.append(t_enqueue)

        if len(batch_frames) >= args.batch_size or finished_streams == streams_per_rank:
            _ = model.predict(batch_frames, device=args.device, verbose=False)
            t_done = time.perf_counter()
            for t_enq in batch_timestamps:
                latencies_ms.append((t_done - t_enq) * 1000.0)
            processed_frames += len(batch_frames)
            batch_frames.clear()
            batch_timestamps.clear()

    if batch_frames:
        _ = model.predict(batch_frames, device=args.device, verbose=False)
        t_done = time.perf_counter()
        for t_enq in batch_timestamps:
            latencies_ms.append((t_done - t_enq) * 1000.0)
        processed_frames += len(batch_frames)

    for t in readers:
        t.join()

    total_time = time.perf_counter() - t_start
    monitor.stop()

    local_fps = processed_frames / total_time
    p95_latency = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    avg_latency = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    
    all_fps = comm.gather(local_fps, root=0)
    all_p95 = comm.gather(p95_latency, root=0)
    all_avg = comm.gather(avg_latency, root=0)

    if rank == 0:
        total_fps = sum(all_fps)
        max_p95 = max(all_p95)
        mean_lat = float(np.mean(all_avg))
        avg_cpu = float(np.mean(monitor.cpu_samples)) if monitor.cpu_samples else 0.0
        avg_gpu = float(np.mean(monitor.gpu_util_samples)) if monitor.gpu_util_samples else 0.0
        max_vram = float(np.max(monitor.gpu_mem_samples)) if monitor.gpu_mem_samples else 0.0

        row = {
            "Device": args.device.upper(),
            "Streams": args.streams,
            "MPI_Ranks": size,
            "OMP_Threads": args.omp_threads,
            "Total_FPS": round(total_fps, 2),
            "Avg_Latency_ms": round(mean_lat, 2),
            "p95_Latency_ms": round(max_p95, 2),
            "CPU_Util_Pct": round(avg_cpu, 1),
            "GPU_Util_Pct": round(avg_gpu, 1),
            "Max_VRAM_MB": round(max_vram, 1),
        }
        print("\n=== BENCHMARK RESULT ===")
        print(json.dumps(row, indent=2))

        df = pd.DataFrame([row])
        header = not os.path.exists("results.csv")
        df.to_csv("results.csv", mode="a", header=header, index=False)

if __name__ == "__main__":
    main()
