import os
import json
import av
import torch
import numpy as np
from transformers import AutoProcessor, AutoModelForImageTextToText

# --------------------------------------------------------------
# 1. 加载 Qwen2-VL
# --------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen2-VL-7B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

processor = AutoProcessor.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

# --------------------------------------------------------------
# 2. 视频切片（每 0.2 秒切一段）
# --------------------------------------------------------------
def cut_video_segments(path, seg_sec=0.2):
    container = av.open(path)
    stream = container.streams.video[0]

    fps = float(stream.average_rate)
    total_frames = stream.frames
    duration_sec = total_frames / fps

    segments = []
    for start_t in np.arange(0, duration_sec, seg_sec):
        end_t = min(start_t + seg_sec, duration_sec)
        segments.append((start_t, end_t))
    return segments, fps


# --------------------------------------------------------------
# 3. 抽取某时间段的帧
# --------------------------------------------------------------
def extract_frames(path, start_t, end_t, fps=2):
    container = av.open(path)
    stream = container.streams.video[0]

    frames = []
    for frame in container.decode(stream):
        t = frame.time
        if t is None:
            continue
        if start_t <= t <= end_t:
            # 每秒抽 fps 帧
            if int(t * fps) % fps == 0:
                frames.append(frame.to_image())
    return frames
# --------------------------------------------------------------
# 4. 构建 Prompt
# --------------------------------------------------------------
def build_prompt(n_images, subtitle=None):
    image_tokens = "\n".join(["<image>"] * n_images)

    p = (
        f"{image_tokens}\n"
        "You are an expert in multimodal audio-video consistency detection. "
        "Determine whether the lip movement matches the audio. "
        "If subtitles are provided, check if the audio matches the subtitle.\n\n"
        'Respond ONLY in JSON: {"result": "consistent|inconsistent", "confidence": 0.xx}\n'
    )

    if subtitle:
        p += f"\nSubtitle: {subtitle}"

    # print("------ PROMPT ------")
    # print(repr(p))
    return p

# --------------------------------------------------------------
# 5. 调用 VLM
# --------------------------------------------------------------
def run_vlm(frames, subtitle=None):

    prompt = build_prompt(len(frames), subtitle)

    inputs = processor(
        text=prompt,
        images=frames,
        return_tensors="pt"
    ).to(device)

    output = model.generate(**inputs, max_new_tokens=64)
    result = processor.decode(output[0], skip_special_tokens=True)
    return result

# --------------------------------------------------------------
# 6. 读取 metadata.min.json 信息
# --------------------------------------------------------------
def load_metadata_min(json_path, video_name):
    with open(json_path, "r") as f:
        data = json.load(f)

    # 去掉扩展名的 basename，例如 "000000"
    stem = os.path.splitext(video_name)[0]
    # 情况 2：顶层是 list：遍历找匹配项
    if isinstance(data, list):
        candidate_keys = [
            "video",
            "video_name",
            "video_id",
            "filename",
            "file",
            "path",
            "video_path"
        ]
        for item in data:
            if not isinstance(item, dict):
                continue
            for k in candidate_keys:
                if k in item:
                    v = str(item[k])
                    base = os.path.basename(v)
                    base_stem = os.path.splitext(base)[0]
                    # 匹配 "000000.mp4" 或 "000000"
                    if base == video_name or base_stem == stem:
                        return item
        # 没找到匹配项
        return {}


# --------------------------------------------------------------
# 7. 主函数：切片 + VLM 输出 + metadata 输出
# --------------------------------------------------------------
def process_video(video_path, metadata_json, subtitle=None):
    video_name = os.path.basename(video_path)
    meta = load_metadata_min(metadata_json, video_name)

    segments, fps = cut_video_segments(video_path, seg_sec=0.2)

    results = []

    for (st, ed) in segments:
        frames = extract_frames(video_path, st, ed, fps=2)

        if len(frames) == 0:
            continue
        
        vlm_out = run_vlm(frames, subtitle)

        results.append({
            "segment": [float(st), float(ed)],
            "vlm_output": vlm_out,
        })

        print(f"[{st:.2f} – {ed:.2f}]  → {vlm_out}")

    return {
        "video": video_name,
        "metadata_min": meta,
        "segments": results
    }


# --------------------------------------------------------------
# 8. 运行示例
# --------------------------------------------------------------
if __name__ == "__main__":
    video_path = "../lavdf_dataset/LAV-DF/test/000000.mp4"
    metadata_json = "../lavdf_dataset/LAV-DF/metadata.min.json"
    
    subtitle = None  # 可选
    

    output = process_video(video_path, metadata_json, subtitle)

    print("\n================= FINAL OUTPUT =================")
    print(json.dumps(output, indent=2, ensure_ascii=False))
