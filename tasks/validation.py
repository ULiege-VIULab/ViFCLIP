import logging

import numpy as np
import torch
import torch.distributed as dist

from models.losses import get_sim
from utils.log import MetricLogger

logger = logging.getLogger(__name__)


def shuffle_frames(image, generator):
    """Permute the T frames of every video of an [B, T, C, H, W] batch independently (content kept, order destroyed)."""
    return torch.stack([video[torch.randperm(video.shape[0], generator=generator)] for video in image])


@torch.no_grad()
def validate(model, data_loader, device, config, prefix=""):
    if dist.get_rank() == 0:  # Only on one rank
        with torch.cuda.amp.autocast(enabled=config.amp_enable, dtype=torch.bfloat16):
            # ViCLIP is a pure dual encoder (no cross-encoder / itm_head): dot-product scores only.
            i2t_x, t2i_x, i2t_emb, t2i_emb = compute_similarities(
                model, data_loader, device, config
            )
        score_pairs = [
            (prefix + "/", i2t_x, t2i_x),
            (prefix + "_emb/", i2t_emb, t2i_emb),
        ]
        res = dict()
        for name, i2t, t2i in score_pairs:
            if i2t is not None:
                txt2img_ids = data_loader.dataset.txt2img
                img2txt_ids = data_loader.dataset.img2txt
                res[name] = retrieval_metrics(i2t, t2i, txt2img_ids, img2txt_ids)
    
    else:
        res = dict()

    res_list = [res]
    dist.broadcast_object_list(res_list, src=0)

    res = res_list[0]
    
    return res


@torch.no_grad()
def compute_similarities(model, data_loader, device, config):
    model.eval()

    media_type = data_loader.dataset.media_type
    logger.info(f"Start evaluation for media_type={media_type}")

    logger.info("Computing dual encoder features...")

    # this computes all features in each GPU
    texts = data_loader.dataset.text
    num_text = len(texts)
    text_bs = 256
    text_feats = []
    for i in range(0, num_text, text_bs):
        text = texts[i : min(num_text, i + text_bs)]
        text_feat = model.encode_text(text)
        text_feats.append(text_feat.cpu())
    text_feats = torch.cat(text_feats, dim=0)
    logger.info("Finished computing text features")

    image_feats = []
    metric_logger = MetricLogger(delimiter="  ")
    header = "extracting image feats"
    iterator = metric_logger.log_every(data_loader, 100, header)
    generator = torch.Generator().manual_seed(config.seed)  # same shuffled test set for every checkpoint
    for image, _ in iterator:
        if config.get("eval_shuffle_frames", False):  # diagnosis: is the score sensitive to frame order?
            image = shuffle_frames(image, generator)
        image = image.to(device, non_blocking=True)
        image_feat = model.encode_vision(image, test=True)
        image_feats.append(image_feat.cpu())
    image_feats = torch.cat(image_feats, dim=0)
    logger.info("Finished feature extraction")
    logger.info("Computing ITC scores [dot-product]")
    i2t_scores, t2i_scores = get_sim(image_feats, text_feats)
    del image_feats, text_feats
    logger.info("Computing ITC scores [dot-product], done!")

    i2t_scores_dsl = i2t_scores * i2t_scores.softmax(dim=0)
    i2t_scores_dsl_T = i2t_scores.T * i2t_scores.T.softmax(dim=0)

    return (
        i2t_scores.cpu().float().numpy(),
        i2t_scores.T.cpu().float().numpy(),
        i2t_scores_dsl.cpu().float().numpy(),
        i2t_scores_dsl_T.cpu().float().numpy(),
    )


@torch.no_grad()
def retrieval_metrics(scores_i2t, scores_t2i, txt2img, img2txt):
    # Images->Text
    ranks = np.zeros(scores_i2t.shape[0])
    for index, score in enumerate(scores_i2t):
        inds = np.argsort(score)[::-1]
        # Score
        gt_txt_ids = img2txt[index]
        if isinstance(gt_txt_ids, int):
            ranks[index] = np.where(inds == gt_txt_ids)[0][0]
        else:
            rank = 1e20
            for i in gt_txt_ids:
                tmp = np.where(inds == i)[0][0]
                if tmp < rank:
                    rank = tmp
            ranks[index] = rank

    # Compute metrics
    tr1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    tr5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    tr10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)

    # Text->Images
    ranks = np.zeros(scores_t2i.shape[0])

    for index, score in enumerate(scores_t2i):
        inds = np.argsort(score)[::-1]
        gt_img_ids = txt2img[index]
        if isinstance(gt_img_ids, int):
            ranks[index] = np.where(inds == gt_img_ids)[0][0]
        else:  # list, used in the case each caption has multiple GT images
            # Score
            rank = 1e20
            for i in gt_img_ids:
                tmp = np.where(inds == i)[0][0]
                if tmp < rank:
                    rank = tmp
            ranks[index] = rank

    # Compute metrics
    ir1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    ir5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    ir10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)

    tr_mean = (tr1 + tr5 + tr10) / 3
    ir_mean = (ir1 + ir5 + ir10) / 3
    r_mean = (tr_mean + ir_mean) / 2

    eval_result = {
        "txt_r1": tr1,
        "txt_r5": tr5,
        "txt_r10": tr10,
        "txt_r_mean": tr_mean,
        "img_r1": ir1,
        "img_r5": ir5,
        "img_r10": ir10,
        "img_r_mean": ir_mean,
        "r_mean": r_mean,
    }
    eval_result = {k: round(v, 2) for k, v in eval_result.items()}
    return eval_result
