"""Fine-tuning on DiDeMo."""
from dataset.paths import available_corpus, dataset_store

_base_ = "finetune_base.py"

train_file = [
    f"{dataset_store}/didemo/didemo_ret_train.json",
    f"{dataset_store}/didemo/videos",
    "video",
]
is_paragraph_retrieval = True
trimmed30 = True
test_file = dict(didemo_ret_test=available_corpus["didemo_ret_test"])
test_types = ["didemo_ret_test"]

scheduler = dict(epochs=8, warmup_epochs=1)
model = dict(vision_encoder=dict(drop_path_rate=0.2))
