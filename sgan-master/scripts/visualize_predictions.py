import argparse
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sgan.data.trajectories import TrajectoryDataset, seq_collate
from sgan.models import TrajectoryGenerator
from sgan.utils import get_dset_path, relative_to_abs


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize Social-GAN predictions for one scene.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dset-type", default="test")
    parser.add_argument("--scene-index", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--ped-index", type=int, default=None)
    parser.add_argument("--output", default="predictions/sgan_scene.png")
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--paper-style", action="store_true")
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--tail-frames", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def to_namespace(values):
    return SimpleNamespace(**values)


def load_checkpoint(model_path, device):
    try:
        return torch.load(str(model_path), map_location=device, weights_only=False)
    except TypeError:
        return torch.load(str(model_path), map_location=device)


def get_generator(checkpoint, device):
    args = to_namespace(checkpoint["args"])
    generator = TrajectoryGenerator(
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        embedding_dim=args.embedding_dim,
        encoder_h_dim=args.encoder_h_dim_g,
        decoder_h_dim=args.decoder_h_dim_g,
        mlp_dim=args.mlp_dim,
        num_layers=args.num_layers,
        noise_dim=args.noise_dim,
        noise_type=args.noise_type,
        noise_mix_type=args.noise_mix_type,
        pooling_type=args.pooling_type,
        pool_every_timestep=args.pool_every_timestep,
        dropout=args.dropout,
        bottleneck_dim=args.bottleneck_dim,
        neighborhood_size=args.neighborhood_size,
        grid_size=args.grid_size,
        batch_norm=args.batch_norm,
    )
    generator.load_state_dict(checkpoint["g_state"])
    generator = generator.to(device)
    generator.eval()
    return generator, args


def load_scene_data(model_args, dset_type, scene_index):
    dset_path = get_dset_path(model_args.dataset_name, dset_type)
    dataset = TrajectoryDataset(
        dset_path,
        obs_len=model_args.obs_len,
        pred_len=model_args.pred_len,
        skip=model_args.skip,
        delim=model_args.delim,
    )
    if scene_index < 0 or scene_index >= len(dataset):
        raise IndexError(f"scene index {scene_index} is out of range for dataset size {len(dataset)}")
    return dataset, seq_collate([dataset[scene_index]])


def move_batch(batch, device):
    return [tensor.to(device) for tensor in batch]


def sample_predictions(generator, obs_traj, obs_traj_rel, seq_start_end, num_samples):
    predictions = []
    with torch.no_grad():
        for _ in range(num_samples):
            pred_rel = generator(obs_traj, obs_traj_rel, seq_start_end)
            pred_abs = relative_to_abs(pred_rel, obs_traj[-1, :, :2])  # 只取位置
            predictions.append(pred_abs.detach().cpu())
    return predictions


def get_scene_index(dataset_size, cli_args):
    if cli_args.scene_index is not None:
        return cli_args.scene_index
    rng = random.Random(cli_args.seed)
    return rng.randrange(dataset_size)


def get_ped_indices(num_peds, ped_index):
    if ped_index is None:
        return list(range(num_peds))
    if ped_index < 0 or ped_index >= num_peds:
        raise IndexError(f"ped index {ped_index} is out of range for scene ped count {num_peds}")
    return [ped_index]


def collect_points(obs_traj, pred_traj_gt, predictions, ped_indices):
    # 关键修复：只取前2维（x,y）
    obs_traj = obs_traj[:, :, :2]
    pred_traj_gt = pred_traj_gt[:, :, :2]

    points = [obs_traj[:, ped_indices, :], pred_traj_gt[:, ped_indices, :]]
    if predictions:
        pred_stack = torch.stack([pred[:, ped_indices, :] for pred in predictions], dim=0)
        points.append(pred_stack.reshape(-1, len(ped_indices), 2))
    stacked = torch.cat(points, dim=0)
    return stacked.reshape(-1, 2).numpy()


def get_colors(num_peds):
    cmap = plt.get_cmap("tab20")
    return [cmap(i % 20) for i in range(num_peds)]


def configure_axis(ax, points, title):
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    x_pad = max(0.8, 0.08 * (x_max - x_min + 1.0))
    y_pad = max(0.8, 0.08 * (y_max - y_min + 1.0))
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("x (meters)")
    ax.set_ylabel("y (meters)")
    ax.set_title(title)


def configure_paper_axis(ax, points, title):
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    x_pad = max(0.8, 0.08 * (x_max - x_min + 1.0))
    y_pad = max(0.8, 0.08 * (y_max - y_min + 1.0))
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)


def get_best_prediction_index(predictions, pred_traj_gt, ped_indices):
    best_index = 0
    best_error = None
    for idx, pred in enumerate(predictions):
        error = torch.norm(
            pred[:, ped_indices, :] - pred_traj_gt[:, ped_indices, :], dim=2
        ).sum().item()
        if best_error is None or error < best_error:
            best_error = error
            best_index = idx
    return best_index


def draw_observed(ax, obs_traj, ped_indices, colors):
    for ped_idx in ped_indices:
        color = colors[ped_idx]
        obs = obs_traj[:, ped_idx, :].numpy()
        ax.plot(
            obs[:, 0], obs[:, 1],
            color=color, linewidth=1.6, marker="o", markersize=3.4, alpha=0.95
        )


def draw_future(ax, future_traj, ped_indices, colors, linewidth, alpha, zorder):
    for ped_idx in ped_indices:
        color = colors[ped_idx]
        fut = future_traj[:, ped_idx, :].numpy()
        ax.plot(
            fut[:, 0], fut[:, 1],
            color=color, linewidth=linewidth, marker="*", markersize=4.2,
            alpha=alpha, zorder=zorder
        )


def plot_paper_style(obs_traj, pred_traj_gt, predictions, ped_indices, output_path, scene_index):
    colors = get_colors(obs_traj.size(1))
    points = collect_points(obs_traj, pred_traj_gt, predictions, ped_indices)
    best_pred_index = get_best_prediction_index(predictions, pred_traj_gt, ped_indices)

    fig, (ax_gt, ax_pred) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    configure_paper_axis(ax_gt, points, "Ground Truth / Observed")
    configure_paper_axis(ax_pred, points, "Model / Observed")

    draw_observed(ax_gt, obs_traj, ped_indices, colors)
    draw_observed(ax_pred, obs_traj, ped_indices, colors)
    draw_future(ax_gt, pred_traj_gt, ped_indices, colors, linewidth=1.8, alpha=0.95, zorder=3)

    for sample_index, pred in enumerate(predictions):
        is_best = sample_index == best_pred_index
        draw_future(
            ax_pred, pred, ped_indices, colors,
            linewidth=1.8 if is_best else 1.1,
            alpha=0.95 if is_best else 0.12,
            zorder=4 if is_best else 2,
        )

    fig.suptitle(f"Scene {scene_index} | {len(predictions)} sampled futures | best sample highlighted", fontsize=11,
                 y=0.98)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_static(obs_traj, pred_traj_gt, predictions, ped_indices, output_path, scene_index):
    colors = get_colors(obs_traj.size(1))
    points = collect_points(obs_traj, pred_traj_gt, predictions, ped_indices)
    fig, ax = plt.subplots(figsize=(8, 8))
    configure_axis(ax, points, f"Scene {scene_index} | {len(predictions)} sampled futures")

    for ped_idx in ped_indices:
        color = colors[ped_idx]
        obs = obs_traj[:, ped_idx, :].numpy()
        gt = pred_traj_gt[:, ped_idx, :].numpy()
        ax.plot(obs[:, 0], obs[:, 1], color=color, linewidth=2.2, marker="o", markersize=3.5,
                label="observed history" if ped_idx == ped_indices[0] else None)
        ax.plot(gt[:, 0], gt[:, 1], color=color, linewidth=2.2, linestyle="-", marker="x", markersize=4.0, alpha=0.95,
                label="ground truth future" if ped_idx == ped_indices[0] else None)
        for sample_id, pred in enumerate(predictions):
            pred_xy = pred[:, ped_idx, :].numpy()
            ax.plot(pred_xy[:, 0], pred_xy[:, 1], color=color, linewidth=1.4, linestyle="--", marker="*",
                    markersize=4.0,
                    alpha=0.18 if len(predictions) > 1 else 0.75,
                    label="sampled future" if ped_idx == ped_indices[0] and sample_id == 0 else None)

    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    cli_args = parse_args()
    use_cuda = torch.cuda.is_available() and not cli_args.cpu
    device = torch.device("cuda:0" if use_cuda else "cpu")
    model_path = Path(cli_args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {model_path}")

    checkpoint = load_checkpoint(model_path, device)
    generator, model_args = get_generator(checkpoint, device)

    dataset = TrajectoryDataset(
        get_dset_path(model_args.dataset_name, cli_args.dset_type),
        obs_len=model_args.obs_len,
        pred_len=model_args.pred_len,
        skip=model_args.skip,
        delim=model_args.delim,
    )
    scene_index = get_scene_index(len(dataset), cli_args)
    _, batch = dataset, seq_collate([dataset[scene_index]])
    batch = move_batch(batch, device)
    obs_traj, pred_traj_gt, obs_traj_rel, _, _, _, seq_start_end = batch

    predictions = sample_predictions(
        generator, obs_traj, obs_traj_rel, seq_start_end, cli_args.num_samples
    )

    obs_cpu = obs_traj.detach().cpu()
    pred_gt_cpu = pred_traj_gt.detach().cpu()
    ped_indices = get_ped_indices(obs_cpu.size(1), cli_args.ped_index)

    output_path = Path(cli_args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if cli_args.animate:
        if cli_args.paper_style:
            save_paper_animation(obs_cpu, pred_gt_cpu, predictions, ped_indices, output_path, scene_index, cli_args.fps,
                                 cli_args.tail_frames)
        else:
            save_animation(obs_cpu, pred_gt_cpu, predictions, ped_indices, output_path, scene_index, cli_args.fps,
                           cli_args.tail_frames)
    else:
        if cli_args.paper_style:
            plot_paper_style(obs_cpu, pred_gt_cpu, predictions, ped_indices, output_path, scene_index)
        else:
            plot_static(obs_cpu, pred_gt_cpu, predictions, ped_indices, output_path, scene_index)

    print("saved visualization:", output_path)
    print("dataset:", model_args.dataset_name, "| split:", cli_args.dset_type, "| scene:", scene_index)
    print("scene pedestrians:", obs_cpu.size(1))
    print("plotted ped indices:", ",".join(str(idx) for idx in ped_indices))


if __name__ == "__main__":
    main()