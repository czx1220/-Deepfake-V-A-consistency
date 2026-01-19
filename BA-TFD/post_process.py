import json
import os.path
from concurrent.futures import ProcessPoolExecutor
from os import cpu_count
from typing import List

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from dataset.lavdf import Metadata
from utils import iou_with_anchors


def soft_nms(df, alpha, t1, t2, fps):
    df = df.sort_values(by="score", ascending=False)
    t_start = list(df.begin.values[:] / fps)
    t_end = list(df.end.values[:] / fps)
    t_score = list(df.score.values[:])

    r_start = []
    r_end = []
    r_score = []

    while len(t_score) > 1 and len(r_score) < 101:
        max_index = t_score.index(max(t_score))
        tmp_iou_list = iou_with_anchors(
            np.array(t_start),
            np.array(t_end), t_start[max_index], t_end[max_index])
        for idx in range(0, len(t_score)):
            if idx != max_index:
                tmp_iou = tmp_iou_list[idx]
                tmp_width = t_end[max_index] - t_start[max_index]
                if tmp_iou > t1 + (t2 - t1) * tmp_width:
                    t_score[idx] *= np.exp(-np.square(tmp_iou) / alpha)

        r_start.append(t_start[max_index])
        r_end.append(t_end[max_index])
        r_score.append(t_score[max_index])
        t_start.pop(max_index)
        t_end.pop(max_index)
        t_score.pop(max_index)

    new_df = pd.DataFrame()
    new_df['score'] = r_score
    new_df['begin'] = r_start
    new_df['end'] = r_end

    new_df['begin'] *= fps
    new_df['end'] *= fps
    return new_df

def strong_hard_nms(
    df,
    fps,
    iou_th=0.6,
    top_k=10,
    score_th=0.0,
):
    """
    Strong Hard Temporal NMS:
    - IoU > iou_th  --> 直接删除
    - 只保留 top_k 个 proposal

    Args:
        df: DataFrame, columns = ['begin', 'end', 'score'] (frame index)
        fps: frame per second
        iou_th: IoU threshold (0.3~0.4 强烈推荐)
        top_k: 保留多少个 proposal (一致性检测推荐 1)
        score_th: 低于该 score 的直接丢弃
    """
    if len(df) == 0:
        return df

    # 过滤低分 + 按 score 排序
    df = df[df.score >= score_th].sort_values("score", ascending=False)

    starts = (df.begin.values / fps).tolist()
    ends   = (df.end.values   / fps).tolist()
    scores = df.score.values.tolist()

    keep_s, keep_e, keep_sc = [], [], []

    while len(scores) > 0 and len(keep_sc) < top_k:
        # 选当前最高分
        idx = int(np.argmax(scores))
        s, e, sc = starts[idx], ends[idx], scores[idx]

        keep_s.append(s)
        keep_e.append(e)
        keep_sc.append(sc)

        # 直接删除 IoU 超阈值的
        new_starts, new_ends, new_scores = [], [], []
        for i in range(len(scores)):
            if i == idx:
                continue
            iou = temporal_iou(s, e, starts[i], ends[i])
            if iou <= iou_th:   # ❗超过阈值的直接不要
                new_starts.append(starts[i])
                new_ends.append(ends[i])
                new_scores.append(scores[i])

        starts, ends, scores = new_starts, new_ends, new_scores

    return pd.DataFrame({
        "score": keep_sc,
        "begin": (np.array(keep_s) * fps).astype(int),
        "end":   (np.array(keep_e) * fps).astype(int),
    })

def temporal_iou(s1, e1, s2, e2):
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return inter / union if union > 0 else 0.0

def video_post_process(meta, model_name, fps=25, alpha=0.4, t1=0.2, t2=0.9, dataset_name="lavdf"):
    file = resolve_csv_file_name(meta, dataset_name)
    df = pd.read_csv(os.path.join("output", "results", model_name, file))

    if len(df) > 1:
        df = soft_nms(df, alpha, t1, t2, fps)
        # df = strong_hard_nms(df, fps)

    df = df.sort_values(by="score", ascending=False)

    proposal_list = []

    for j in range(len(df)):
        proposal_list.append([
            df.score.values[j],
            df.begin.values[j].item(),
            df.end.values[j].item()
        ])

    return [meta.file, proposal_list]


def resolve_csv_file_name(meta: Metadata, dataset_name: str = "lavdf") -> str:
    if dataset_name == "lavdf":
        return meta.file.split("/")[-1].replace(".mp4", ".csv")
    else:
        raise NotImplementedError


def post_process(model_name: str, metadata: List[Metadata], fps=25,
    alpha=0.4, t1=0.2, t2=0.9, dataset_name="lavdf"
):
    with ProcessPoolExecutor(cpu_count() // 2 - 1) as executor:
        futures = []
        for meta in metadata:
            futures.append(executor.submit(video_post_process, meta, model_name, fps,
                alpha, t1, t2, dataset_name
            ))

        results = dict(map(lambda x: x.result(), tqdm(futures)))

    with open(os.path.join("output", "results", f"{model_name}.json"), "w") as f:
        json.dump(results, f, indent=4)
