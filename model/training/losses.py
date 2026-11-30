"""PPI2 implementation: losses; inputs/outputs follow original function signatures."""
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

def info_nce_loss(z_gnn, z_seq, tau=0.07):
    """
    z_gnn, z_seq: [N, D]，已 normalize
    """
    logits = torch.matmul(z_gnn, z_seq.t()) / tau   # [N, N]

    labels = torch.arange(z_gnn.size(0), device=z_gnn.device)

    loss_g2s = F.cross_entropy(logits, labels)
    loss_s2g = F.cross_entropy(logits.t(), labels)

    return (loss_g2s + loss_s2g) / 2


def off_diagonal(x: torch.Tensor) -> torch.Tensor:
    """
    返回矩阵 x 的非对角元素（一维向量）
    x: [D, D]
    """
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def covariance(z: torch.Tensor) -> torch.Tensor:
    """
    计算协方差矩阵
    z: [N, D] (建议已 centered)
    返回: [D, D]
    """
    n = z.size(0)
    return (z.T @ z) / (n - 1)


def barlow_twins_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    lambd: float = 5e-3,
    eps: float = 1e-9
) -> torch.Tensor:
    """
    Barlow Twins loss

    z1, z2: [N, D] (两种 view 的表示)
    推荐：不要先做 L2 normalize；Barlow Twins 通常用 BN 标准化即可。
    这里实现的是论文/常用版本：对 batch 做标准化 -> 相关矩阵 -> 单位阵约束。

    lambd: 非对角项权重（常见 5e-3）
    """
    assert z1.shape == z2.shape
    N, D = z1.shape

    # 标准化：每一维在 batch 上 0均值/1方差
    z1 = (z1 - z1.mean(dim=0)) / (z1.std(dim=0) + eps)
    z2 = (z2 - z2.mean(dim=0)) / (z2.std(dim=0) + eps)

    # cross-correlation: [D, D]
    c = (z1.T @ z2) / N

    # 对角项：(c_ii - 1)^2
    on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()

    # 非对角项：c_ij^2
    off_diag = off_diagonal(c).pow_(2).sum()

    return on_diag + lambd * off_diag


def vicreg_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    sim_coeff: float = 25.0,
    var_coeff: float = 25.0,
    cov_coeff: float = 1.0,
    eps: float = 1e-4
) -> torch.Tensor:
    """
    VICReg loss

    z1, z2: [N, D]
    sim_coeff/var_coeff/cov_coeff: 三项权重（VICReg 常用默认）
    eps: 数值稳定 + variance margin 用
    """
    assert z1.shape == z2.shape
    N, D = z1.shape

    # 1) invariance (similarity) term
    sim_loss = F.mse_loss(z1, z2)

    # 2) variance term: std 每一维要 >= 1
    z1_centered = z1 - z1.mean(dim=0)
    z2_centered = z2 - z2.mean(dim=0)

    std_z1 = torch.sqrt(z1_centered.var(dim=0) + eps)
    std_z2 = torch.sqrt(z2_centered.var(dim=0) + eps)

    var_loss = torch.mean(F.relu(1.0 - std_z1)) + torch.mean(F.relu(1.0 - std_z2))

    # 3) covariance term: off-diagonal(cov) -> 0
    cov_z1 = (z1_centered.T @ z1_centered) / (N - 1)  # [D, D]
    cov_z2 = (z2_centered.T @ z2_centered) / (N - 1)

    cov_loss = off_diagonal(cov_z1).pow_(2).sum() / D + off_diagonal(cov_z2).pow_(2).sum() / D

    return sim_coeff * sim_loss + var_coeff * var_loss + cov_coeff * cov_loss

