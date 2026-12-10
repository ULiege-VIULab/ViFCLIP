"""Fine-tuning on MSR-VTT (9k train split)."""
from dataset.paths import available_corpus, dataset_store

_base_ = "finetune_base.py"

train_file = [
    f"{dataset_store}/WebVid/anno_downstream/msrvtt_ret_train9k.json",
    f"{dataset_store}/WebVid/msrvtt_2fps_224",
    "video",
]
test_file = dict(msrvtt_1k_test=available_corpus["msrvtt_1k_test"])
test_types = ["msrvtt_1k_test"]

scheduler = dict(epochs=7, warmup_epochs=1)
model = dict(vision_encoder=dict(drop_path_rate=0.3))
