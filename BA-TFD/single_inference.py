from model import BatfdPlus
from utils import read_json, read_video, padding_video, padding_audio, resize_video, iou_with_anchors, ioa_with_anchors
import os
from einops import rearrange
from dataclasses import dataclass
from typing import Optional, List, Callable, Any, Union, Tuple
from torch import Tensor
from torch.nn import functional as F, Identity
import torch
import torchaudio
from pathlib import Path
import numpy as np

@dataclass
class Metadata:
    file: str
    n_fakes: int
    fake_periods: List[List[int]]
    duration: float
    original: Optional[str]
    modify_video: bool
    modify_audio: bool
    split: str
    video_frames: int
    audio_channels: int
    audio_frames: int


# 1. load model
ckpt_path = "./ckpt/batfd_plus_default/batfd_plus_default-epoch=21-val_loss=0.081.ckpt"
model = BatfdPlus.load_from_checkpoint(ckpt_path)
model.eval().cuda()

# root_path = "/data/xk/xuke/AVT_consistency_czx/lavdf_dataset/LAV-DF"
# metadata: List[Metadata] = read_json(os.path.join(root_path, "metadata.min.json"), lambda x: Metadata(**x))
# metadata = [each for each in metadata if each.split == "test"]

frame_padding: int = 512
fps: int = 25
video_padding = frame_padding
audio_padding = int(frame_padding / fps * 16000)
video_transform: Callable[[Tensor], Tensor] = Identity()
audio_transform: Callable[[Tensor], Tensor] = Identity()
# max_duration = 40
# temporal_gap = 1 / max_duration

# # [-0.05, ..., 0.985]
# anchor_x_min = [temporal_gap * (i - 0.5) for i in range(video_padding)]
# # [0.05, ..., 0.995]
# anchor_x_max = [temporal_gap * (i + 0.5) for i in range(video_padding)]

# def __getitem__(index: int):
#     meta = metadata[index]
#     video, audio, _ = read_video(os.path.join(root_path, meta.file))
#     video = padding_video(video, target=video_padding)
#     audio = padding_audio(audio, target=audio_padding)

#     video = video_transform(video)
#     audio = audio_transform(audio)

#     video = rearrange(resize_video(video, (96, 96)), "t c h w -> c t h w")
#     audio = _get_log_mel_spectrogram(audio)


#     label = get_label_with_match_scores(meta)
#     outputs = [video, audio, *label] + get_meta_attr(meta, video, audio, label)

#     # if self.return_file_name:
#     #     outputs.append(meta.file)

#     return outputs

def _get_log_mel_spectrogram(audio: Tensor) -> Tensor:
    ms = torchaudio.transforms.MelSpectrogram(n_fft=321, n_mels=64)
    spec = torch.log(ms(audio[:, 0]) + 0.01)
    assert spec.shape == (64, 2048), "Wrong log mel-spectrogram setup in Dataset"
    return spec

# def gen_audio_video_labels(label_fake: Tensor, meta: Metadata):
#     label_real = torch.zeros(label_fake.size(), dtype=label_fake.dtype, device=label_fake.device)
#     v_label = label_fake if meta.modify_video else label_real
#     a_label = label_fake if meta.modify_audio else label_real
#     return a_label, v_label

# def get_meta_attr(meta: Metadata, video: Tensor, audio: Tensor, label: Tuple[Tensor, Tensor, Tensor]):
#     fusion_bm_label, fusion_start_label, fusion_end_label = label

#     a_bm_label, v_bm_label = gen_audio_video_labels(fusion_bm_label, meta)
#     a_start_label, v_start_label = gen_audio_video_labels(fusion_start_label, meta)
#     a_end_label, v_end_label = gen_audio_video_labels(fusion_end_label, meta)

#     frame_label_real = torch.zeros(512)
#     frame_label_fake = torch.zeros(512)
#     for begin, end in meta.fake_periods:
#         begin = int(begin * 25)
#         end = int(end * 25)
#         frame_label_fake[begin: end] = 1

#     v_frame_label = frame_label_fake if meta.modify_video else frame_label_real
#     a_frame_label = frame_label_fake if meta.modify_audio else frame_label_real

#     contrast_label = 0 if meta.modify_audio or meta.modify_video else 1

#     return [
#         meta.video_frames, v_bm_label, a_bm_label, v_frame_label, a_frame_label, contrast_label,
#         a_start_label, v_start_label, a_end_label, v_end_label
#     ]


# def get_label_with_match_scores(meta: Metadata) -> Tuple[Tensor, Tensor, Tensor]:
#     Path(os.path.join(root_path, "label")).mkdir(parents=True, exist_ok=True)
#     Path(os.path.join(root_path, "match_scores")).mkdir(parents=True, exist_ok=True)

#     boundary_map_file_name = meta.file.split("/")[-1].split(".")[0] + ".npy"
#     boundary_map_file_path = os.path.join(root_path, "label", boundary_map_file_name)

#     match_scores_file_name = meta.file.split("/")[-1].split(".")[0] + ".npz"
#     match_scores_file_path = os.path.join(root_path, "match_scores", match_scores_file_name)

#     if os.path.exists(boundary_map_file_path) and os.path.exists(match_scores_file_path):
#         try:
#             boundary_map = np.load(boundary_map_file_path)
#             match_scores = np.load(match_scores_file_path)
#         except ValueError:
#             pass
#         else:
#             return (
#                 torch.tensor(boundary_map),
#                 torch.tensor(match_scores["match_score_start"]),
#                 torch.tensor(match_scores["match_score_end"])
#             )

#     boundary_map, match_score_start, match_score_end = _get_train_label(
#         meta.video_frames, meta.fake_periods, meta.video_frames
#     )

#     # cache label
#     np.save(boundary_map_file_path, boundary_map.numpy())
#     np.savez(
#         match_scores_file_path,
#         match_score_start=match_score_start.numpy(),
#         match_score_end=match_score_end.numpy()
#     )

#     return boundary_map, match_score_start, match_score_end

# def _get_train_label(frames, video_labels, temporal_scale, fps=25):
#     corrected_second = frames / fps
#     temporal_gap = 1 / temporal_scale

#     ##############################################################################################
#     # change the measurement from second to percentage
#     gt_bbox = []
#     for j in range(len(video_labels)):
#         tmp_start = max(min(1, video_labels[j][0] / corrected_second), 0)
#         tmp_end = max(min(1, video_labels[j][1] / corrected_second), 0)
#         gt_bbox.append([tmp_start, tmp_end])

#     ####################################################################################################
#     # generate R_s and R_e
#     gt_bbox = torch.tensor(gt_bbox)
#     if len(gt_bbox) > 0:
#         gt_xmins = gt_bbox[:, 0]
#         gt_xmaxs = gt_bbox[:, 1]
#     else:
#         gt_xmins = np.array([])
#         gt_xmaxs = np.array([])
#     #####################################################################################################

#     gt_iou_map = torch.zeros([max_duration, temporal_scale])
#     if len(gt_bbox) > 0:
#         for begin in range(temporal_scale):
#             for duration in range(max_duration):
#                 end = begin + duration
#                 if end > temporal_scale:
#                     break
#                 gt_iou_map[duration, begin] = torch.max(
#                     iou_with_anchors(begin * temporal_gap, (end + 1) * temporal_gap, gt_xmins, gt_xmaxs))
#                 # [i, j]: Start in i, end in j.

#     ##########################################################################################################
#     gt_iou_map = F.pad(gt_iou_map.float(), pad=[0, video_padding - frames, 0, 0])

#     gt_len_small = 3 * temporal_gap
#     gt_start_bboxs = np.stack((gt_xmins - gt_len_small / 2, gt_xmins + gt_len_small / 2), axis=1)
#     gt_end_bboxs = np.stack((gt_xmaxs - gt_len_small / 2, gt_xmaxs + gt_len_small / 2), axis=1)

#     ##########################################################################################################
#     # calculate the ioa for all timestamp
#     if len(gt_start_bboxs) > 0:
#         match_score_start = []
#         for jdx in range(len(anchor_x_min)):
#             match_score_start.append(np.max(ioa_with_anchors(anchor_x_min[jdx], anchor_x_max[jdx],
#                 gt_start_bboxs[:, 0], gt_start_bboxs[:, 1])))

#         match_score_end = []
#         for jdx in range(len(anchor_x_min)):
#             match_score_end.append(np.max(ioa_with_anchors(anchor_x_min[jdx], anchor_x_max[jdx],
#                 gt_end_bboxs[:, 0], gt_end_bboxs[:, 1])))
#         match_score_start = torch.Tensor(match_score_start)
#         match_score_end = torch.Tensor(match_score_end)
#     else:
#         match_score_start = torch.zeros(len(anchor_x_min))
#         match_score_end = torch.zeros(len(anchor_x_min))
#     ############################################################################################################
#     return gt_iou_map, match_score_start, match_score_end

import pandas as pd
def bm_map_to_df_single(
    bm_map: Tensor,
    n_frames: int,
    start: Optional[Tensor] = None,
    end: Optional[Tensor] = None,
):
    """
    完全等价于 SaveToCsvCallback.gen_df_for_batfd_plus
    """
    if hasattr(bm_map, "detach"):
        bm_map = bm_map.detach().cpu().numpy()

    if start is not None:
        start = start.detach().cpu().numpy()
    if end is not None:
        end = end.detach().cpu().numpy()

    D, T = bm_map.shape
    rows = []

    for d in range(D):
        if d <= 0:
            continue
        for t in range(T):
            e = t + d
            if e > n_frames:
                continue
            score = bm_map[d, t]
            if start is not None and end is not None:
                score = score * start[t] * end[e]
            rows.append([t, e, score])

    df = pd.DataFrame(rows, columns=["begin", "end", "score"])

    # 官方：先按 begin / end 排序
    df = df.sort_values(["begin", "end"]).reset_index(drop=True)

    return df

from post_process import soft_nms,strong_hard_nms
def infer_single_video(
    model,
    video,
    audio,
    n_frames,
    fps=25,
    alpha=0.4,
    t1=0.2,
    t2=0.9,
    top_k=10
):
    model.eval()

    with torch.no_grad():
        (
            bm_p, bm_c, bm_pc,
            cbg_start, cbg_end,
            *_,
        ) = model(video, audio)

        # 🔴 情况 1：CBG 没启用（你现在这个 ckpt）
        if cbg_start is None or cbg_end is None:
            bm_map = (bm_p[0] + bm_c[0] + bm_pc[0]) / 3
            start = None
            end = None

        # 🟢 情况 2：CBG 启用（你未来用 0.01 训练的 ckpt）
        else:
            cbg_start_back, cbg_end_back = model.forward_back(
                torch.flip(video, dims=(2,)),
                torch.flip(audio, dims=(2,))
            )

            bm_map, start, end = model.post_process_predict(
                bm_p[0], bm_c[0], bm_pc[0],
                cbg_start[0], cbg_end[0],
                cbg_start_back[0], cbg_end_back[0]
            )

    # bm_map → proposals dataframe
    df = bm_map_to_df_single(
        bm_map,
        n_frames=n_frames,
        start=start,
        end=end,
        )
    
    # soft-nms（直接用你给的函数）
    if len(df) > 1:
        # df = soft_nms(df, alpha, t1, t2, fps)
        df = strong_hard_nms(df, fps)


    df = df.sort_values(by="score", ascending=False)

    # 输出 top-K 不一致片段
    proposals = []
    for i in range(min(top_k, len(df))):
        proposals.append({
            "score": float(df.score.values[i]),
            "begin": int(df.begin.values[i]),
            "end": int(df.end.values[i]),
        })

    return proposals

import os
from dataclasses import dataclass
from typing import List, Optional
from utils import read_json

@dataclass
class Metadata:
    file: str
    n_fakes: int
    fake_periods: List[List[float]]
    duration: float
    original: Optional[str]
    modify_video: bool
    modify_audio: bool
    split: str
    video_frames: int
    audio_channels: int
    audio_frames: int


def show_metadata_for_mp4(
    root_path: str,
    mp4_relative_path: str,
):
    """
    root_path: LAV-DF 根目录
    mp4_relative_path: e.g. 'test/000000.mp4'
    """

    metadata_path = os.path.join(root_path, "metadata.min.json")

    metadata = read_json(
        metadata_path,
        lambda x: Metadata(**x)
    )

    for meta in metadata:
        if meta.file == mp4_relative_path:
            print("✅ Found metadata for:", mp4_relative_path)
            print("-" * 50)
            print(f"split          : {meta.split}")
            print(f"duration (s)   : {meta.duration}")
            print(f"video_frames   : {meta.video_frames}")
            print(f"modify_video   : {meta.modify_video}")
            print(f"modify_audio   : {meta.modify_audio}")
            print(f"n_fakes        : {meta.n_fakes}")
            print(f"fake_periods   : {meta.fake_periods}")
            print(f"original video : {meta.original}")
            print("-" * 50)

            # 一致性视角下的解释
            if meta.modify_video or meta.modify_audio:
                print("🔴 Consistency label: INCONSISTENT")
            else:
                print("🟢 Consistency label: CONSISTENT")

            return meta

    print("❌ No metadata found for:", mp4_relative_path)
    return None




if __name__ == "__main__":

    # index = 1
    # meta = metadata[index]   # ✅ 关键：在这里定义 meta
    # sample = __getitem__(index)
    # video = sample[0].unsqueeze(0).cuda()
    # audio = sample[1].unsqueeze(0).cuda()

# /data/xk/xuke/AVT_consistency_czx/lavdf_dataset/LAV-DF/test/000000.mp4
    root_path = "/data/xk/xuke/AVT_consistency_czx/lavdf_dataset/LAV-DF"
    mp4_relative_path = "test/000001.mp4"
    # mp4_path = "../lavdf_dataset/LAV-DF/test/000001.mp4"
    mp4_path = "./czx_cutall.mp4"

    video, audio, info = read_video(mp4_path)

    n_frames = video.shape[0]   # ✅ 原始帧数
    fps = info["video_fps"]  

    video = padding_video(video, target=video_padding)
    audio = padding_audio(audio, target=audio_padding)

    video = video_transform(video)
    audio = audio_transform(audio)

    video = rearrange(resize_video(video, (96, 96)), "t c h w -> c t h w")
    audio = _get_log_mel_spectrogram(audio)

    video = video.unsqueeze(0).cuda()
    audio = audio.unsqueeze(0).cuda()



    proposals = infer_single_video(
                    model,
                    video,
                    audio,
                    n_frames=n_frames,
                    fps=fps,
                )

    print("Predicted inconsistent segments:")
    for p in proposals:
        print({
            "score": p["score"],
            "begin_frame": p["begin"],
            "end_frame": p["end"],
            "begin_time": p["begin"] / fps,
            "end_time": p["end"] / fps,
        })

    

    show_metadata_for_mp4(root_path, mp4_relative_path)