"""Fine-tuning on MSVD."""
from dataset.paths import available_corpus, dataset_store

_base_ = "finetune_base.py"

train_file = [
    f"{dataset_store}/MSVD/msvd_ret_train.json",
    f"{dataset_store}/MSVD/YouTubeClips/",
    "video",
]
flatten_caption_lists = True
eval_freq = 5
test_file = dict(msvd_ret_test=available_corpus["msvd_ret_test"])
test_types = ["msvd_ret_test"]

scheduler = dict(epochs=20, warmup_epochs=1)
model = dict(vision_encoder=dict(drop_path_rate=0.2))
