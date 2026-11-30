"""PPI2 implementation: profiler; inputs/outputs follow original function signatures."""
import os

import time

import math

import random

import numpy as np

import argparse

import torch

import torch.nn as nn

from model.data.gnn_data import GNN_DATA

from model.models.gnn_models import ppi_model

from model.utils.utils import Metrictor_PPI, print_file, set_seed

from tensorboardX import SummaryWriter

from tqdm import tqdm

import torch.nn.functional as F

import torch

import torch.nn.functional as F

def count_trainable_params(model):
    """
    统计可训练参数量，单位 M。
    这里只统计 requires_grad=True 的参数。
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


@torch.no_grad()
def profile_inference_efficiency(
    batch,
    p_x_all,
    p_edge_all,
    p_edge_arr,
    p_seq_all,
    model,
    graph,
    device,
    save_path,
    batch_size=11000,
    warmup_steps=5,
    repeat=5,
    use_best_ckpt=True,
):
    """
    推理效率分析。

    输出指标：
    1. params_m: 可训练参数量，单位 M
    2. time_s_full_eval_mean: 完整验证集推理平均耗时，单位秒
    3. time_s_full_eval_std: 多次重复推理耗时标准差，单位秒
    4. time_ms_per_batch: 平均每个 batch 推理耗时，单位 ms
    5. time_s_per_1k_edges: 每 1000 条 PPI 边推理耗时，单位秒
    6. peak_mem_gb: 峰值 GPU 显存，单位 GB

    注意：
    - 不参与训练；
    - 不反向传播；
    - 使用 model.eval()；
    - 使用 return_align=False，只测真实推理需要的 final logits。
    """

    profile_path = os.path.join(save_path, "efficiency_profile.txt")

    # ========== 1. 加载验证集最优模型 ==========
    ckpt_path = os.path.join(save_path, "gnn_model_valid_best.ckpt")

    if use_best_ckpt and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        print_file(
            f"[Efficiency] Loaded best checkpoint from {ckpt_path}",
            save_file_path=profile_path
        )
    else:
        print_file(
            "[Efficiency] Best checkpoint not found. Profiling current model state.",
            save_file_path=profile_path
        )

    model.eval()

    # ========== 2. 构造验证边 batch ==========
    edge_ids = list(graph.val_mask)
    total_eval_edges = len(edge_ids)
    steps = math.ceil(total_eval_edges / batch_size)

    edge_batches = []
    for step in range(steps):
        if step == steps - 1:
            valid_edge_id = edge_ids[step * batch_size:]
        else:
            valid_edge_id = edge_ids[step * batch_size: step * batch_size + batch_size]
        edge_batches.append(valid_edge_id)

    # ========== 3. 参数量 ==========
    params_m = count_trainable_params(model)

    # ========== 4. warm-up ==========
    # GPU 第一次 forward 会有 kernel 初始化开销，正式计时前需要 warm-up。
    for i in range(min(warmup_steps, len(edge_batches))):
        valid_edge_id = edge_batches[i]
        _ = model(
            batch,
            p_x_all,
            p_edge_all,
            p_edge_arr,
            p_seq_all,
            graph.edge_index,
            valid_edge_id,
            graph,
            return_align=False
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    # ========== 5. 正式计时 ==========
    repeat_times = []

    for r in range(repeat):
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        start = time.perf_counter()

        for valid_edge_id in edge_batches:
            _ = model(
                batch,
                p_x_all,
                p_edge_all,
                p_edge_arr,
                p_seq_all,
                graph.edge_index,
                valid_edge_id,
                graph,
                return_align=False
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        elapsed = time.perf_counter() - start
        repeat_times.append(elapsed)

    repeat_times = np.array(repeat_times, dtype=float)

    time_s_full_eval_mean = repeat_times.mean()
    time_s_full_eval_std = repeat_times.std(ddof=1) if repeat > 1 else 0.0
    time_ms_per_batch = (time_s_full_eval_mean / steps) * 1000.0
    time_s_per_1k_edges = time_s_full_eval_mean / total_eval_edges * 1000.0

    if device.type == "cuda":
        peak_mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    else:
        peak_mem_gb = 0.0

    # ========== 6. 保存结果 ==========
    msg = (
        "\n[Efficiency profiling]\n"
        f"num_eval_edges: {total_eval_edges}\n"
        f"num_batches: {steps}\n"
        f"batch_size: {batch_size}\n"
        f"params_m: {params_m:.6f}\n"
        f"time_s_full_eval_mean: {time_s_full_eval_mean:.6f}\n"
        f"time_s_full_eval_std: {time_s_full_eval_std:.6f}\n"
        f"time_ms_per_batch: {time_ms_per_batch:.6f}\n"
        f"time_s_per_1k_edges: {time_s_per_1k_edges:.6f}\n"
        f"peak_mem_gb: {peak_mem_gb:.6f}\n"
    )

    print(msg)
    print_file(msg, save_file_path=profile_path)

    # 同时保存 csv，方便后面汇总画 e 图
    csv_path = os.path.join(save_path, "efficiency_profile.csv")
    with open(csv_path, "w") as f:
        f.write(
            "num_eval_edges,num_batches,batch_size,params_m,"
            "time_s_full_eval_mean,time_s_full_eval_std,"
            "time_ms_per_batch,time_s_per_1k_edges,peak_mem_gb\n"
        )
        f.write(
            f"{total_eval_edges},{steps},{batch_size},{params_m:.6f},"
            f"{time_s_full_eval_mean:.6f},{time_s_full_eval_std:.6f},"
            f"{time_ms_per_batch:.6f},{time_s_per_1k_edges:.6f},{peak_mem_gb:.6f}\n"
        )

    return {
        "num_eval_edges": total_eval_edges,
        "num_batches": steps,
        "batch_size": batch_size,
        "params_m": params_m,
        "time_s_full_eval_mean": time_s_full_eval_mean,
        "time_s_full_eval_std": time_s_full_eval_std,
        "time_ms_per_batch": time_ms_per_batch,
        "time_s_per_1k_edges": time_s_per_1k_edges,
        "peak_mem_gb": peak_mem_gb,
    }

