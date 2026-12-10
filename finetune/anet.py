"""Fine-tuning on ActivityNet Captions."""
from dataset.paths import available_corpus, dataset_store

_base_ = "finetune_base.py"

# train_file[1] must be the folder of the training videos
train_file = [
    f"{dataset_store}/activitynet/activitynet_captions_train.json",
    f"{dataset_store}/activitynet/videos_reencoded",
    "video",
]
is_paragraph_retrieval = True
test_file = dict(anet_ret_val=available_corpus["anet_ret_val"])
test_types = ["anet_ret_val"]

scheduler = dict(epochs=5, warmup_epochs=1)
model = dict(vision_encoder=dict(drop_path_rate=0.3))
