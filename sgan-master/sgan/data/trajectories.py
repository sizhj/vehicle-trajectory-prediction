import logging
import os
import math

import numpy as np

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


def seq_collate(data):
    if len(data) == 0:
        dummy = torch.zeros(1, 4, 8, dtype=torch.float)
        return (dummy, dummy, dummy, dummy, torch.zeros(1), torch.zeros(1, 8), torch.LongTensor([[0,1]]))

    (obs_seq_list, pred_seq_list, obs_seq_rel_list, pred_seq_rel_list,
     non_linear_ped_list, loss_mask_list) = zip(*data)

    _len = [len(seq) for seq in obs_seq_list]
    cum_start_idx = [0] + np.cumsum(_len).tolist()
    seq_start_end = [[start, end]
                     for start, end in zip(cum_start_idx, cum_start_idx[1:])]

    # cat along num_peds dimension, then permute to (seq_len, total_peds, feature)
    obs_traj = torch.cat(obs_seq_list, dim=0).permute(2, 0, 1)      # (obs_len, total_peds, 4)
    pred_traj = torch.cat(pred_seq_list, dim=0).permute(2, 0, 1)    # (pred_len, total_peds, 2)
    obs_traj_rel = torch.cat(obs_seq_rel_list, dim=0).permute(2, 0, 1)  # (obs_len, total_peds, 4)
    pred_traj_rel = torch.cat(pred_seq_rel_list, dim=0).permute(2, 0, 1) # (pred_len, total_peds, 2)

    non_linear_ped = torch.cat(non_linear_ped_list)
    loss_mask = torch.cat(loss_mask_list, dim=0)
    seq_start_end = torch.LongTensor(seq_start_end)

    return (obs_traj, pred_traj, obs_traj_rel, pred_traj_rel, non_linear_ped, loss_mask, seq_start_end)


def read_file(_path, delim='\t'):
    data = []
    if delim == 'tab':
        delim = '\t'
    elif delim == 'space':
        delim = ' '
    with open(_path, 'r') as f:
        for line in f:
            line = line.strip().split(delim)
            line = [float(i) for i in line]
            data.append(line)
    return np.asarray(data)


def poly_fit(traj, traj_len, threshold):
    t = np.linspace(0, traj_len - 1, traj_len)
    res_x = np.polyfit(t, traj[0, -traj_len:], 2, full=True)[1]
    res_y = np.polyfit(t, traj[1, -traj_len:], 2, full=True)[1]
    if res_x + res_y >= threshold:
        return 1.0
    else:
        return 0.0


class TrajectoryDataset(Dataset):
    def __init__(
        self, data_dir, obs_len=8, pred_len=12, skip=1, threshold=0.002,
        min_ped=1, delim='\t'
    ):
        super(TrajectoryDataset, self).__init__()

        self.data_dir = data_dir
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.skip = skip
        self.seq_len = self.obs_len + self.pred_len
        self.delim = delim

        all_files = os.listdir(self.data_dir)
        all_files = [os.path.join(self.data_dir, _path) for _path in all_files]
        num_peds_in_seq = []
        seq_list = []
        seq_list_rel = []
        loss_mask_list = []
        non_linear_ped = []
        for path in all_files:
            data = read_file(path, delim)
            frames = np.unique(data[:, 0]).tolist()
            frame_data = []
            for frame in frames:
                frame_data.append(data[frame == data[:, 0], :])
            num_sequences = int(
                math.ceil((len(frames) - self.seq_len + 1) / skip))

            for idx in range(0, num_sequences * self.skip + 1, skip):
                curr_seq_data = np.concatenate(
                    frame_data[idx:idx + self.seq_len], axis=0)
                peds_in_curr_seq = np.unique(curr_seq_data[:, 1])
                curr_seq_rel = np.zeros((len(peds_in_curr_seq), 2, self.seq_len))
                curr_seq = np.zeros((len(peds_in_curr_seq), 2, self.seq_len))
                curr_loss_mask = np.zeros((len(peds_in_curr_seq), self.seq_len))
                num_peds_considered = 0
                _non_linear_ped = []
                for _, ped_id in enumerate(peds_in_curr_seq):
                    curr_ped_seq = curr_seq_data[curr_seq_data[:, 1] == ped_id, :]
                    curr_ped_seq = np.around(curr_ped_seq, decimals=4)
                    pad_front = frames.index(curr_ped_seq[0, 0]) - idx
                    pad_end = frames.index(curr_ped_seq[-1, 0]) - idx + 1
                    if pad_end - pad_front != self.seq_len:
                        continue
                    curr_ped_seq = np.transpose(curr_ped_seq[:, 2:])
                    rel_curr_ped_seq = np.zeros(curr_ped_seq.shape)
                    rel_curr_ped_seq[:, 1:] = curr_ped_seq[:, 1:] - curr_ped_seq[:, :-1]
                    _idx = num_peds_considered
                    curr_seq[_idx, :, pad_front:pad_end] = curr_ped_seq
                    curr_seq_rel[_idx, :, pad_front:pad_end] = rel_curr_ped_seq
                    _non_linear_ped.append(poly_fit(curr_ped_seq, self.pred_len, threshold))
                    curr_loss_mask[_idx, pad_front:pad_end] = 1
                    num_peds_considered += 1

                if num_peds_considered > min_ped:
                    non_linear_ped += _non_linear_ped
                    num_peds_in_seq.append(num_peds_considered)
                    loss_mask_list.append(curr_loss_mask[:num_peds_considered])
                    seq_list.append(curr_seq[:num_peds_considered])
                    seq_list_rel.append(curr_seq_rel[:num_peds_considered])

        self.num_seq = len(seq_list)
        seq_list = np.concatenate(seq_list, axis=0)
        seq_list_rel = np.concatenate(seq_list_rel, axis=0)
        loss_mask_list = np.concatenate(loss_mask_list, axis=0)
        non_linear_ped = np.asarray(non_linear_ped)


        obs_abs = seq_list[:, :, :self.obs_len]                    # (total_peds, 2, obs_len)
        obs_rel = seq_list_rel[:, :, :self.obs_len]

        obs_abs = torch.from_numpy(obs_abs).type(torch.float)
        obs_rel = torch.from_numpy(obs_rel).type(torch.float)

        vel_abs = torch.zeros_like(obs_abs)
        if obs_abs.shape[2] > 1:
            vel_abs[:, :, 1:] = obs_abs[:, :, 1:] - obs_abs[:, :, :-1]

        vel_rel = torch.zeros_like(obs_rel)
        if obs_rel.shape[2] > 1:
            vel_rel[:, :, 1:] = obs_rel[:, :, 1:] - obs_rel[:, :, :-1]

        obs_traj_with_vel = torch.cat([obs_abs, vel_abs], dim=1)   # (total_peds, 4, obs_len)
        obs_traj_rel_with_vel = torch.cat([obs_rel, vel_rel], dim=1)

        # 保持原始约定： (num_peds, feature, seq_len)
        self.obs_traj = obs_traj_with_vel
        self.obs_traj_rel = obs_traj_rel_with_vel

        self.pred_traj = torch.from_numpy(seq_list[:, :, self.obs_len:]).type(torch.float)
        self.pred_traj_rel = torch.from_numpy(seq_list_rel[:, :, self.obs_len:]).type(torch.float)

        self.loss_mask = torch.from_numpy(loss_mask_list).type(torch.float)
        self.non_linear_ped = torch.from_numpy(non_linear_ped).type(torch.float)

        cum_start_idx = [0] + np.cumsum(num_peds_in_seq).tolist()
        self.seq_start_end = [
            (start, end)
            for start, end in zip(cum_start_idx, cum_start_idx[1:])
        ]

    def __len__(self):
        return self.num_seq

    def __getitem__(self, index):
        start, end = self.seq_start_end[index]
        if end - start <= 0:
            dummy_obs = torch.zeros(1, 4, self.obs_len, dtype=torch.float)
            dummy_pred = torch.zeros(1, 2, self.pred_len, dtype=torch.float)
            dummy_rel = torch.zeros(1, 4, self.obs_len, dtype=torch.float)
            dummy_mask = torch.ones(1, self.seq_len, dtype=torch.float)
            return [dummy_obs, dummy_pred, dummy_rel, dummy_rel, torch.zeros(1), dummy_mask]

        return [
            self.obs_traj[start:end],
            self.pred_traj[start:end],
            self.obs_traj_rel[start:end],
            self.pred_traj_rel[start:end],
            self.non_linear_ped[start:end],
            self.loss_mask[start:end, :]
        ]