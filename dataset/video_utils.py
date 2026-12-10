"""
Modified from https://github.com/m-bain/frozen-in-time/blob/22a91d78405ec6032fdf521ae1ff5573358e632f/base/base_dataset.py
"""
import random

import decord
import numpy as np
from decord import VideoReader

decord.bridge.set_bridge("torch")


def get_frame_indices(num_frames, vlen, sample='rand'):
    """`num_frames` indices out of `vlen`: one per interval of a uniform split, random ('rand') or central ('middle')."""
    if sample not in ("rand", "middle"):
        raise ValueError(f"Unknown frame sampling: {sample!r} (expected 'rand' or 'middle')")
    acc_samples = min(num_frames, vlen)
    # split the video into `acc_samples` intervals, and sample from each interval.
    intervals = np.linspace(start=0, stop=vlen, num=acc_samples + 1).astype(int)
    ranges = []
    for idx, interv in enumerate(intervals[:-1]):
        ranges.append((interv, intervals[idx + 1] - 1))
    if sample == 'rand':
        try:
            frame_indices = [random.choice(range(x[0], x[1])) for x in ranges]
        except:
            frame_indices = np.random.permutation(vlen)[:acc_samples]
            frame_indices.sort()
            frame_indices = list(frame_indices)
    else:
        frame_indices = [(x[0] + x[1]) // 2 for x in ranges]

    if len(frame_indices) < num_frames:  # padded with last frame
        padded_frame_indices = [frame_indices[-1]] * num_frames
        padded_frame_indices[:len(frame_indices)] = frame_indices
        frame_indices = padded_frame_indices
    return frame_indices


def read_frames_decord(video_path, num_frames, sample='rand', trimmed30=False):
    video_reader = VideoReader(video_path, num_threads=1)
    vlen = len(video_reader)
    fps = video_reader.get_avg_fps()
    duration = vlen / float(fps)

    # only use top 30 seconds
    if trimmed30 and duration > 30:
        duration = 30
        vlen = int(30 * float(fps))

    frame_indices = get_frame_indices(num_frames, vlen, sample=sample)
    frames = video_reader.get_batch(frame_indices)  # (T, H, W, C), torch.uint8
    frames = frames.permute(0, 3, 1, 2)  # (T, C, H, W), torch.uint8
    return frames, frame_indices, duration
