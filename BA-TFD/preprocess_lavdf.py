# preprocess_lavdf.py

import os
import argparse
from typing import List

import torch
from einops import rearrange
from tqdm import tqdm

from dataset.lavdf import Metadata, Lavdf   # 复用你刚才那份代码里的类
from utils import read_json, read_video, padding_video, padding_audio, resize_video


# python preprocess_lavdf.py \
#   --data_root ../lavdf_dataset/LAV-DF \
#   --frame_padding 512 \
#   --max_duration 40 \
#   --fps 25 \
#   --require_match_scores


def preprocess_lavdf(
    data_root: str,
    frame_padding: int = 512,
    max_duration: int = 40,
    fps: int = 25,
    require_match_scores: bool = False,
):
    """
    把 LAV-DF 的 mp4 预处理成 .pt:
    每个 .pt 里面包含:
        - video: (C, T, H, W)
        - audio: (n_mels, T_spec)
        - label 或 (boundary_map + match_scores)
    """

    metadata_path = os.path.join(data_root, "metadata.min.json")
    assert os.path.exists(metadata_path), f"{metadata_path} not found"

    # 读 metadata
    metadata: List[Metadata] = read_json(
        metadata_path, lambda x: Metadata(**x)
    )

    print(f"Total metadata entries: {len(metadata)}")

    # 计算和 Lavdf 一样的 audio_padding
    audio_padding = int(frame_padding / fps * 16000)

    # 建一个 helper Lavdf，只为了复用 get_label / get_label_with_match_scores
    label_helper = Lavdf(
        subset="train",          # 随便写一个 split，这里不重要
        root=data_root,
        frame_padding=frame_padding,
        max_duration=max_duration,
        fps=fps,
        metadata=[],             # 不用它自己的 metadata
        get_meta_attr=None,
        require_match_scores=require_match_scores,
        return_file_name=False,
    )

    for meta in tqdm(metadata, desc="Preprocessing LAV-DF"):
        # mp4 路径
        video_path = os.path.join(data_root, meta.file)

        # 生成 .pt 保存路径：root/preprocessed/train/xxxx.pt
        pt_path = os.path.join(
            data_root,
            "preprocessed",
            meta.file.replace(".mp4", ".pt")
        )
        os.makedirs(os.path.dirname(pt_path), exist_ok=True)

        # 如果已经存在，就跳过（防止中断后重复跑）
        if os.path.exists(pt_path):
            continue

        # --------- 1. 解码视频 + 音频 ---------
        video, audio, _ = read_video(video_path)

        # --------- 2. 对齐长度（和 Dataset 里保持一致） ---------
        video = padding_video(video, target=frame_padding)
        audio = padding_audio(audio, target=audio_padding)

        # --------- 3. 做 transform（这里默认 Identity，和 Lavdf 一致） ---------
        # 如果以后你在 Lavdf.__init__ 里给 video_transform/audio_transform 换成别的，
        # 这里可同步过来。
        # video_transform = Identity()
        # audio_transform = Identity()

        # --------- 4. resize + rearrange 到 (C, T, H, W) ---------
        video = resize_video(video, (96, 96))          # (T, C, H, W)
        video = rearrange(video, "t c h w -> c t h w")

        # --------- 5. mel 频谱（直接复用 Lavdf 的静态方法） ---------
        audio_mel = Lavdf._get_log_mel_spectrogram(audio)

        # --------- 6. label / boundary map ---------
        if not require_match_scores:
            label = label_helper.get_label(meta)
            data = {
                "video": video,
                "audio": audio_mel,
                "label": label,
            }
        else:
            boundary_map, ms_start, ms_end = label_helper.get_label_with_match_scores(meta)
            data = {
                "video": video,
                "audio": audio_mel,
                "boundary_map": boundary_map,
                "match_score_start": ms_start,
                "match_score_end": ms_end,
            }

        # 可以顺便把 meta 存进去，调试有用（可选）
        data["meta"] = meta.__dict__

        torch.save(data, pt_path)

    print("✅ Preprocess finished. All .pt saved under preprocessed/ directory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="LAV-DF root dir (contains metadata.min.json, train/dev/test folders)",
    )
    parser.add_argument("--frame_padding", type=int, default=512)
    parser.add_argument("--max_duration", type=int, default=40)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument(
        "--require_match_scores",
        action="store_true",
        help="If set, will also store boundary_map + match_score_start/end (for BA-TFD+).",
    )
    args = parser.parse_args()

    preprocess_lavdf(
        data_root=args.data_root,
        frame_padding=args.frame_padding,
        max_duration=args.max_duration,
        fps=args.fps,
        require_match_scores=args.require_match_scores,
    )
