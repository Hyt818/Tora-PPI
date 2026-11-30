"""PPI2 implementation: trainer; inputs/outputs follow original function signatures."""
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

from model.training.losses import info_nce_loss, vicreg_loss
def train(batch, p_x_all, p_edge_all, p_edge_arr, p_seq_all, model, graph, ppi_list, loss_fn, optimizer, device,
          result_file_path, summary_writer, save_path,
          batch_size=512, epochs=1000, scheduler=None,
          got=True):
    global_step = 0
    global_best_valid_f1 = 0.0
    global_best_valid_f1_epoch = 0

    stop_training = False

    truth_edge_num = graph.edge_index.shape[1] // 2
    count = 1
    for epoch in range(epochs):
        if stop_training: 
            print_file("Stopping training as learning rate dropped below 1e-6",
                       save_file_path=result_file_path)
            break

        recall_sum = 0.0
        precision_sum = 0.0
        f1_sum = 0.0
        loss_sum = 0.0

        steps = math.ceil(len(graph.train_mask) / batch_size)

        model.train()

        random.shuffle(graph.train_mask)
        random.shuffle(graph.train_mask_got)

        
        for step in range(steps):
            if step == steps - 1:
                if got:
                    train_edge_id = graph.train_mask_got[step * batch_size:]
                else:
                    train_edge_id = graph.train_mask[step * batch_size:]
                  
            else:
                if got:
                    train_edge_id = graph.train_mask_got[step * batch_size: step * batch_size + batch_size]
                else:
                    train_edge_id = graph.train_mask[step * batch_size: step * batch_size + batch_size]
                   

            if got:
                output, z_gnn, z_seq,  g, s = model(batch, p_x_all, p_edge_all, p_edge_arr, p_seq_all,
                                    graph.edge_index_got, train_edge_id, graph, return_align=True)
                label = graph.edge_attr_got[train_edge_id]
            else:
                output, z_gnn, z_seq, g, s = model(batch, p_x_all, p_edge_all, p_edge_arr, p_seq_all,
                             graph.edge_index, train_edge_id, graph, return_align=True)

                label = graph.edge_attr_1[train_edge_id]

            label = label.type(torch.FloatTensor).to(device)

            loss = loss_fn(output, label)

            align_weight = 0.02
            graph_weight = 0.02
            tau = 0.01      
            ppi_loss = loss_fn(output, label)
            align_loss = info_nce_loss(z_gnn, z_seq, tau=tau)
            graph_loss = vicreg_loss(g, s)
            loss = ppi_loss + align_weight * align_loss + graph_weight * graph_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            m = nn.Sigmoid()
            pre_result = (m(output) > 0.5).type(torch.FloatTensor).to(device)

            metrics = Metrictor_PPI(pre_result.cpu().data, label.cpu().data, m(output).cpu().data)

            metrics.show_result()

            recall_sum += metrics.Recall
            precision_sum += metrics.Precision
            f1_sum += metrics.F1
            loss_sum += loss.item()

  
            summary_writer.add_scalar('train/align_loss', align_loss.item(), global_step)
            summary_writer.add_scalar('train/graph_loss', graph_loss.item(), global_step)
            summary_writer.add_scalar('train/ppi_loss', ppi_loss.item(), global_step)
            summary_writer.add_scalar('train/total_loss', loss.item(), global_step)

            summary_writer.add_scalar('train/precision', metrics.Precision, global_step)
            summary_writer.add_scalar('train/recall', metrics.Recall, global_step)
            summary_writer.add_scalar('train/F1', metrics.F1, global_step)

            global_step += 1
            print_file("epoch: {}, step: {}, Train: label_loss: {}, precision: {}, recall: {}, f1: {}"
                       .format(epoch, step, loss.item(), metrics.Precision, metrics.Recall, metrics.F1))

        torch.save({'epoch': epoch,
                    'state_dict': model.state_dict()},
                   os.path.join(save_path, 'gnn_model_train.ckpt'))

        valid_pre_result_list = []
        valid_label_list = []
        true_prob_list = []
        valid_loss_sum = 0.0

        model.eval()

        valid_steps = math.ceil(len(graph.val_mask) / batch_size)

        with torch.no_grad():
            for step in range(valid_steps):
                if step == valid_steps - 1:
                    valid_edge_id = graph.val_mask[step * batch_size:]
                else:
                    valid_edge_id = graph.val_mask[step * batch_size: step * batch_size + batch_size]

                output = model(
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

                label = graph.edge_attr_1[valid_edge_id]
                label = label.type(torch.FloatTensor).to(device)

                loss = loss_fn(output, label)
                valid_loss_sum += loss.item()

                m = nn.Sigmoid()
                pre_result = (m(output) > 0.5).type(torch.FloatTensor).to(device)

                valid_pre_result_list.append(pre_result.cpu().data)
                valid_label_list.append(label.cpu().data)
                true_prob_list.append(m(output).cpu().data)

        valid_pre_result_list = torch.cat(valid_pre_result_list, dim=0)
        valid_label_list = torch.cat(valid_label_list, dim=0)
        true_prob_list = torch.cat(true_prob_list, dim = 0)

        metrics = Metrictor_PPI(valid_pre_result_list, valid_label_list, true_prob_list)

        metrics.show_result()

        recall = recall_sum / steps
        precision = precision_sum / steps
        f1 = f1_sum / steps
        loss = loss_sum / steps

        valid_loss = valid_loss_sum / valid_steps

        if scheduler is not None:
            current_lr = scheduler.optimizer.param_groups[0]['lr']
            if current_lr < 1e-6:
                stop_training = True

        if scheduler != None:
            scheduler.step(loss)
            print_file("epoch: {}, now learning rate: {}".format(epoch, scheduler.optimizer.param_groups[0]['lr']),
                       save_file_path=result_file_path)

            if stop_training:
                print_file("Learning rate dropped below 1e-6. Final validation results:",
                           save_file_path=result_file_path)
                torch.save({'epoch': epoch,
                           'state_dict': model.state_dict()},
                          os.path.join(save_path, 'gnn_model_final.ckpt'))
                break

        if global_best_valid_f1 < metrics.F1:
            global_best_valid_f1 = metrics.F1
            global_best_valid_f1_epoch = epoch

            torch.save({'epoch': epoch,
                        'state_dict': model.state_dict()},
                       os.path.join(save_path, 'gnn_model_valid_best.ckpt'))

        summary_writer.add_scalar('valid/precision', metrics.Precision, global_step)
        summary_writer.add_scalar('valid/recall', metrics.Recall, global_step)
        summary_writer.add_scalar('valid/F1', metrics.F1, global_step)
        summary_writer.add_scalar('valid/loss', valid_loss, global_step)

        print_file(
            "epoch: {}, Training_avg: label_loss: {}, recall: {}, precision: {}, F1: {}, Validation_avg: loss: {}, recall: {}, precision: {}, F1: {}, Best valid_f1: {}, in {} epoch"
                .format(epoch, loss, recall, precision, f1, valid_loss, metrics.Recall, metrics.Precision, metrics.F1,
                        global_best_valid_f1, global_best_valid_f1_epoch), save_file_path=result_file_path)

