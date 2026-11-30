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

from model.training.losses import info_nce_loss, off_diagonal, covariance, barlow_twins_loss, vicreg_loss
from model.training.helpers import multi2big_x, multi2big_batch, multi2big_edge, boolean_string
from model.training.profiler import count_trainable_params, profile_inference_efficiency
from model.training.trainer import train
parser = argparse.ArgumentParser(description='HIGH-PPI_model_training')

parser.add_argument('--ppi_path', default='./data/SHS27k/protein.actions.SHS27k.txt', type=str,
                    help="ppi path")

parser.add_argument('--pseq_path', default='./data/SHS27k/protein.SHS27k.sequences.dictionary.tsv', type=str,
                    help="protein sequence path")

parser.add_argument('--vec_path', default='./data/SHS27k/vec5_CTC.txt', type=str,
                    help='protein sequence vector path')

parser.add_argument('--p_feat_matrix', default='./data/SHS27k/FSP_residue_Embedding.pt', type=str,
                    help="protein feature matrix")

parser.add_argument('--p_sequence_feat', default='./data/SHS27k/FSP_sequence_Embedding.pt', type=str,
                    help="protein feature matrix")

parser.add_argument('--p_adj_matrix', default='./data/SHS27k/edge_index_ppr.npy', type=str,
                    help="protein adjacency matrix")

parser.add_argument('--p_adj_arr', default='./data/SHS27k/edge_attr_ppr.npy', type=str,
                    help="protein adjacency matrix")

parser.add_argument('--split', default='random', type=str,
                    help='split method, random, bfs or dfs')

parser.add_argument('--save_path', default='./results', type=str,
                    help="save folder")

parser.add_argument('--epoch_num', default=500, type=int,
                    help='train epoch number')

parser.add_argument('--seed_num', default=1, type=int,
                    help='seed number')

parser.add_argument('--subgraph_hop', default=1, type=int,
                    help='subgraph hop')

parser.add_argument('--run_id', default=1, type=int,
                    help='run id')

parser.add_argument('--cuda', default=0, type=int,
                    help='CUDA device id, e.g. 0 or 1. Use -1 for CPU')


parser.add_argument('--config', default=None, help='YAML configuration; PPI2 fixed training settings are validated')

def parse_args():
    probe, _ = parser.parse_known_args()
    if probe.config:
        import yaml
        from pathlib import Path
        with open(probe.config) as handle:
            config = yaml.safe_load(handle) or {}
        fixed = {
            'batch_size': 11000, 'learning_rate': 0.00025,
            'weight_decay': 0.0005, 'scheduler_factor': 0.8,
            'scheduler_patience': 10, 'enable_early_stop': True,
            'early_stop_lr': 1e-6,
        }
        profile = {'enabled': True, 'batch_size': 11000, 'warmup_steps': 5,
                   'repeat': 5, 'use_best_ckpt': True}
        for section, expected in [('training', fixed), ('profiling', profile)]:
            for key, value in config.get(section, {}).items():
                if key in expected and value != expected[key]:
                    parser.error(f'{section}.{key} must be {expected[key]} to preserve PPI2 behavior')
        allowed = {a.dest for a in parser._actions}
        defaults = {}
        for section in ('experiment', 'paths', 'training'):
            for key, value in config.get(section, {}).items():
                if key in allowed:
                    defaults[key] = value
                elif key not in fixed and key not in ('name', 'dataset', 'split_path'):
                    parser.error(f'Unsupported configuration key: {section}.{key}')
        parser.set_defaults(**defaults)
        args = parser.parse_args()
        split_path = config.get('paths', {}).get('split_path')
        expected_path = Path('split_data') / args.split / f'SHS27k_split_{args.split}_seed{args.seed_num}.json'
        if split_path and Path(split_path).resolve() != expected_path.resolve():
            parser.error('split_path must match the PPI2 split/seed naming convention')
        return args
    return parser.parse_args()

def main():
    args = parse_args()
    ppi_data = GNN_DATA(ppi_path=args.ppi_path)
    ppi_data.get_feature_origin(pseq_path=args.pseq_path,
                                vec_path=args.vec_path)

    ppi_data.generate_data()

    train_valid_index_path = os.path.join("split_data", f"{args.split}")
    train_valid_index_path = os.path.join(train_valid_index_path, "SHS27k_split_{}_seed{}.json".format(args.split, args.seed_num))
    ppi_data.split_dataset(train_valid_index_path=train_valid_index_path, random_new=False,
                           mode=args.split)
    
    graph = ppi_data.data
    ppi_list = ppi_data.ppi_list

    graph.train_mask = ppi_data.ppi_split_dict['train_index']
    if 'test_index' in ppi_data.ppi_split_dict:
        graph.val_mask = ppi_data.ppi_split_dict['test_index']
    elif 'valid_index' in ppi_data.ppi_split_dict:
        graph.val_mask = ppi_data.ppi_split_dict['valid_index']
    else:
        raise KeyError("Split file must contain either 'test_index' or 'valid_index'.")

    from model.graph.subgraph import SubgraphsData, extract_subgraphs, to_sparse, combine_subgraphs

    graph = SubgraphsData(**{k: v for k, v in graph})

    train_e = graph.edge_index[:, graph.train_mask]             
    train_e = torch.cat([train_e, train_e[[1, 0]]], dim=1)   

    subgraphs_nodes_mask, subgraphs_edges_mask, hop_indicator_dense = extract_subgraphs(
        train_e, graph.num_nodes,
        num_hops=args.subgraph_hop, walk_length=0,
        p=1, q=1, repeat=1
    )

    subgraphs_nodes, subgraphs_edges, hop_indicator = to_sparse(
        subgraphs_nodes_mask, subgraphs_edges_mask, hop_indicator_dense
    )

    combined_subgraphs = combine_subgraphs(
        train_e, subgraphs_nodes, subgraphs_edges,
        num_selected=graph.num_nodes, num_nodes=graph.num_nodes
    )

    graph.subgraphs_batch = subgraphs_nodes[0]
    graph.subgraphs_nodes_mapper = subgraphs_nodes[1]
    graph.subgraphs_edges_mapper = subgraphs_edges[1]
    graph.combined_subgraphs = combined_subgraphs
    graph.hop_indicator = hop_indicator
    graph.__num_nodes__ = graph.num_nodes
    # -----------------------------------------------

    p_x_all = torch.load(args.p_feat_matrix)
    p_edge_all = np.load(args.p_adj_matrix, allow_pickle=True)
    p_edge_arr = np.load(args.p_adj_arr, allow_pickle=True)
    
    p_x_all, x_num_index = multi2big_x(p_x_all)
    p_edge_all, p_edge_arr, edge_num_index = multi2big_edge(p_edge_all, p_edge_arr, x_num_index)


    batch = multi2big_batch(x_num_index)+1

    p_seq_all = torch.load(args.p_sequence_feat)
    p_seq_all = torch.tensor(p_seq_all)


    print("train gnn, train_num: {}, valid_num: {}".format(len(graph.train_mask), len(graph.val_mask)))

    graph.edge_index_got = torch.cat(
        (graph.edge_index[:, graph.train_mask], graph.edge_index[:, graph.train_mask][[1, 0]]), dim=1)
    graph.edge_attr_got = torch.cat((graph.edge_attr_1[graph.train_mask], graph.edge_attr_1[graph.train_mask]), dim=0)
    graph.train_mask_got = [i for i in range(len(graph.train_mask))]

    if args.cuda >= 0 and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.cuda}')
    else:
        device = torch.device('cpu')

    print(f'Using device: {device}')


    graph.to(device)

    model = ppi_model()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00025, weight_decay=5e-4)


    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.8, patience=10,
                                                           verbose=True)
    save_path = args.save_path
    loss_fn = nn.BCEWithLogitsLoss().to(device)

    os.makedirs(save_path, exist_ok=True)

    time_stamp = time.strftime("%Y-%m-%d %H-%M-%S")
    save_path = os.path.join(save_path, "SHS27k")
    save_path = os.path.join(save_path, f"{args.split}")
    save_path = os.path.join(save_path, "seed_{}_run_id_{}_{}".format(args.seed_num, args.run_id, time_stamp))

    result_file_path = os.path.join(save_path, "valid_results.txt")
    config_path = os.path.join(save_path, "config.txt")
    os.makedirs(save_path, exist_ok=True)

    import json
    with open(config_path, 'w', encoding='utf-8') as handle:
        json.dump(vars(args), handle, indent=2, ensure_ascii=False)

    summary_writer = SummaryWriter(save_path)

    train(batch, p_x_all, p_edge_all, p_edge_arr, p_seq_all, model, graph, ppi_list, loss_fn, optimizer, device,
          result_file_path, summary_writer, save_path,
          batch_size=11000, epochs=args.epoch_num, scheduler=scheduler,
          got=True)
    

    profile_inference_efficiency(
        batch=batch,
        p_x_all=p_x_all,
        p_edge_all=p_edge_all,
        p_edge_arr=p_edge_arr,
        p_seq_all=p_seq_all,
        model=model,
        graph=graph,
        device=device,
        save_path=save_path,
        batch_size=11000,
        warmup_steps=5,
        repeat=5,
        use_best_ckpt=True,
    )

    summary_writer.close()

if __name__ == "__main__":
    args1 = parse_args()
    set_seed(args1.seed_num)
    main()
