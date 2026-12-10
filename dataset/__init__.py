import logging
import os

import torch
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from dataset.caption_dataset import VidTxtRetEvalDataset, VidTxtRetTrainDataset
from dataset.dataloader import MetaLoader
from dataset.pyarrow_dataset import PyArrowVidTxtRetTrainDataset

logger = logging.getLogger(__name__)


def get_media_type(dataset_config):
    """Every dataset is [annotation file, video root, "video"]; image and video-only datasets are not supported."""
    if len(dataset_config) == 3 and dataset_config[2] == "video":
        return "video"
    raise ValueError(f"Expected [annotation file, video root, 'video'], got {dataset_config}")


def is_arrow_annotation(dataset_config):
    return dataset_config[0].lower().endswith((".arrow", ".ipc", ".feather"))


def _normalize_for(config):
    vision_enc_name = config.model.vision_encoder.name
    if "swin" in vision_enc_name or "vit" in vision_enc_name: #ImageNet normalization for swin and vit models
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
    elif "beit" in vision_enc_name:
        mean = (0.5, 0.5, 0.5)  # for all beit model except IN1K finetuning
        std = (0.5, 0.5, 0.5)
    elif "clip" in vision_enc_name:
        mean = (0.48145466, 0.4578275, 0.40821073)
        std = (0.26862954, 0.26130258, 0.27577711)
    else:
        raise ValueError

    return transforms.Normalize(mean, std)


def build_test_transform(config):
    """The evaluation transform of every benchmark: (T, 3, H, W) uint8 -> resize -> [0, 1] -> normalize."""
    return transforms.Compose(
        [
            transforms.Resize(
                (config.inputs.image_res, config.inputs.image_res),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.Lambda(lambda x: x.float().div(255.0)),
            _normalize_for(config),
        ]
    )


def create_dataset(dataset_type, config):
    normalize = _normalize_for(config)

    # loaded images and videos are torch.Tensor of torch.uint8 format,
    # ordered as (T, 1 or 3, H, W) where T=1 for image
    type_transform = transforms.Lambda(lambda x: x.float().div(255.0)) # convert to float and normalize to [0, 1]

    # image and video transforms for training and testing
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop( # crop between 50% and 100% of the original size, then resize to target resolution (interpolation)
                config.inputs.image_res,
                scale=(0.5, 1.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
            type_transform, # convert to float and normalize to [0, 1]
            normalize, #ImageNet normalization for swin and vit models
        ]
    )
    test_transform = build_test_transform(config)


    # takes the config.inputs.video_input arguments
    video_only_dataset_kwargs_train = dict(
        sample_type=config.inputs.video_input.sample_type,
        num_frames=config.inputs.video_input.num_frames,
        num_tries=3,  # false tolerance -- if a video fails to load, try 3 times before giving up (to avoid crashing the training)
    )
    video_only_dataset_kwargs_eval = dict(
        sample_type=config.inputs.video_input.sample_type_test,
        num_frames=config.inputs.video_input.num_frames_test,
        num_tries=1,  # we want to have predictions for all videos
    )


    if dataset_type in ["ret_train", "ret_eval"]:  # for didemo and activitynet captions
        is_paragraph_retrieval = config.get("is_paragraph_retrieval", False)
        video_only_dataset_kwargs_eval["is_paragraph_retrieval"] = is_paragraph_retrieval
        video_only_dataset_kwargs_train["is_paragraph_retrieval"] = is_paragraph_retrieval

    if dataset_type in ["pt_train", "ret_train"]:
        # convert to list of lists
        train_files = (
            [config.train_file] if isinstance(config.train_file[0], str) else config.train_file
        )
        train_media_types = sorted(list({get_media_type(e) for e in train_files}))
        if dataset_type == "ret_train":
            assert (
                len(train_media_types) == 1
            ), f"retrieval downstream should only have one media type, got {train_media_types}"

        train_datasets = []
        for m in train_media_types:
            # dataset of the same media_type will be mixed in a single Dataset object
            _train_files = [e for e in train_files if get_media_type(e) == m] # if the media type is "video", then _train_files will contain all the video training files

            if dataset_type == "pt_train":
                datasets = []
                for train_file in _train_files:
                    # Pretraining reads Arrow annotations only (preprocess/json_to_arrow.py builds them).
                    if not is_arrow_annotation(train_file):
                        raise ValueError(f"Pretraining needs Arrow annotations (.arrow/.ipc/.feather), got {train_file[0]}")
                    dataset_kwargs = dict(
                        ann_file=train_file,
                        transform=train_transform,
                        num_epochs=config.scheduler.epochs,
                    )
                    dataset_kwargs["caption_sampling"] = config.get(
                        "caption_sampling", "original"
                    )
                    dataset_kwargs["dual_short_field"] = config.get(
                        "short_caption", "original_internvid"
                    )
                    dataset_kwargs["dual_long_field"] = config.get(
                        "long_caption", "denoised_detailed_tarsier"
                    )
                    dataset_kwargs["dual_random_fields"] = config.get(
                        "random_dual_fields", False
                    )
                    if config.get("use_subcaption_alignment", False):
                        dataset_kwargs["num_subcaptions"] = config.get("num_subcaptions", 3)
                        dataset_kwargs["subcaption_max_sentences"] = config.get("subcaption_max_sentences", 3)
                    dataset_kwargs.update(video_only_dataset_kwargs_train)
                    datasets.append(PyArrowVidTxtRetTrainDataset(**dataset_kwargs))
                dataset = ConcatDataset(datasets)
                train_datasets.append(dataset)
            else:
                dataset_kwargs = dict(
                    ann_file=_train_files,
                    transform=train_transform,
                    trimmed30=config.get(
                        "trimmed30", False
                    ), # use the first 30s for didemo
                )
                dataset_kwargs.update(video_only_dataset_kwargs_train)
                # opt-in (fine-tuning, e.g. MSVD): one training row per caption of a caption list
                dataset_kwargs["flatten_caption_lists"] = config.get("flatten_caption_lists", False)
                dataset = VidTxtRetTrainDataset(**dataset_kwargs)
                train_datasets.append(dataset)
        return train_datasets

    elif dataset_type == "pt_eval":
        test_datasets = []
        test_dataset_names = []
        # multiple test datasets, all separate
        for name, data_cfg in config.test_file.items():
            get_media_type(data_cfg)  # validates the [annotation file, video root, "video"] format
            # Validation during pretraining is optional: a set whose files are absent is skipped, training goes on.
            missing = [path for path in data_cfg[:2] if not os.path.exists(path)]
            if missing:
                logger.warning(f"Validation set {name} skipped, not found: {missing}. Training continues without it: "
                               f"ckpt_latest.pth is saved every epoch, ckpt_best.pth is not written.")
                continue
            test_dataset_names.append(name)
            dataset_kwargs = dict(
                ann_file=[data_cfg],
                transform=test_transform,
                trimmed30=config.get(
                    "trimmed30", False
                ), # use the first 30s for didemo
                is_paragraph_retrieval=config.get(
                    "is_paragraph_retrieval", False
                ), # concat per-segment captions into one paragraph, e.g. didemo
            )
            dataset_kwargs.update(video_only_dataset_kwargs_eval)
            test_datasets.append(VidTxtRetEvalDataset(**dataset_kwargs))
        return test_datasets, test_dataset_names

    elif dataset_type == "ret_eval":
        test_datasets = []
        test_dataset_names = []
        # multiple test datasets, all separate
        for name, data_cfg in config.test_file.items():
            get_media_type(data_cfg)  # validates the [annotation file, video root, "video"] format
            test_dataset_names.append(name)
            dataset_kwargs = dict(
                ann_file=[data_cfg],
                transform=test_transform,
                trimmed30=config.get(
                    "trimmed30", False
                ), # use the first 30s for didemo
            )
            dataset_kwargs.update(video_only_dataset_kwargs_eval)
            test_datasets.append(VidTxtRetEvalDataset(**dataset_kwargs))
        return test_datasets, test_dataset_names


def create_sampler(datasets, shuffles, num_tasks, global_rank):
    samplers = []
    for dataset, shuffle in zip(datasets, shuffles):
        sampler = torch.utils.data.DistributedSampler(
            dataset, num_replicas=num_tasks, rank=global_rank, shuffle=shuffle
        )
        samplers.append(sampler)
    return samplers


def create_loader(datasets, samplers, batch_size, num_workers, is_trains, collate_fns):
    loaders = []
    for dataset, sampler, bs, n_worker, is_train, collate_fn in zip(
        datasets, samplers, batch_size, num_workers, is_trains, collate_fns
    ):
        if is_train:
            shuffle = sampler is None
            drop_last = True
            pin_memory = True
        else:
            shuffle = False
            drop_last = False
            pin_memory = False
        persistent_workers = False
        loader_kwargs = dict(
            batch_size=bs,
            num_workers=n_worker,
            pin_memory=pin_memory,
            sampler=sampler,
            shuffle=shuffle,
            collate_fn=collate_fn,
            drop_last=drop_last,
            persistent_workers=persistent_workers,
        )
        if n_worker > 0:
            loader_kwargs["prefetch_factor"] = 1
        loader = DataLoader(dataset, **loader_kwargs)
        loaders.append(loader)
    return loaders


