"""PPI2 implementation: helpers; inputs/outputs follow original function signatures."""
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

def multi2big_x(x_ori):
    x_cat = torch.zeros(1, 320)
    x_num_index = torch.zeros(1474)
    # for i in range(1474):
    for i in tqdm(range(1474), desc="Processing node features", unit="graph"):
        x_now = torch.tensor(x_ori[i])
        x_num_index[i] = torch.tensor(x_now.size(0))
        x_cat = torch.cat((x_cat, x_now), 0)
    return x_cat[1:, :], x_num_index


def multi2big_batch(x_num_index):
    num_sum = x_num_index.sum()
    num_sum = num_sum.int()
    batch = torch.zeros(num_sum)
    count = 1
    # for i in range(1,1474):
    for i in tqdm(range(1, 1474), desc="Creating batch indices", unit="graph"):
        zj1 = x_num_index[:i]
        zj11 = zj1.sum()
        zj11 = zj11.int()
        zj22 = zj11 + x_num_index[i]
        zj22 = zj22.int()
        size1 = x_num_index[i]
        size1 = size1.int()
        tc = count * torch.ones(size1)
        batch[zj11:zj22] = tc
        test = batch[zj11:zj22]
        count = count + 1
    batch = batch.int()
    return batch


def multi2big_edge(edge_ori, edge_arr_ori, num_index):
    edge_cat = torch.zeros(2, 1)
    edge_arr_cat = torch.zeros(1)
    edge_num_index = torch.zeros(1474)

    # for i in range(1474):
    for i in tqdm(range(1474), desc="Processing edges", unit="graph"):
        edge_index_p = edge_ori[i]
        edge_index_p = np.asarray(edge_index_p)
        edge_index_p = torch.tensor(edge_index_p.T)
        edge_num_index[i] = torch.tensor(edge_index_p.size(1))

        edge_attr_i = edge_arr_ori[i]
        edge_attr_i = torch.tensor(edge_attr_i)

        if i == 0:
            offset = 0
        else:
            zj = torch.tensor(num_index[:i])
            offset = zj.sum()

        edge_cat = torch.cat((edge_cat, edge_index_p + offset), 1)
        edge_arr_cat = torch.cat((edge_arr_cat, edge_attr_i))

    return edge_cat[:, 1:], edge_arr_cat[1:], edge_num_index


def boolean_string(s):
    if s not in {'False', 'True'}:
        raise ValueError('Not a valid boolean string')
    return s == 'True'

