"""Fine-tuning on LSMDC. The training clips are license-gated: put them in the folder of train_file[1]."""
from dataset.paths import dataset_store

_base_ = "finetune_base.py"

train_file = [
    f"{dataset_store}/WebVid/anno_downstream/lsmdc_ret_train.json",
    f"{dataset_store}/lsmdc_train_videos",
    "video",
]
test_file = dict(lsmdc_ret_test=[
    f"{dataset_store}/WebVid/anno_downstream/LSMDC16_challenge_1000_publictest.json",
    f"{dataset_store}/lsmdc_test_set/videos",
    "video",
])
test_types = ["lsmdc_ret_test"]

scheduler = dict(epochs=10, warmup_epochs=1)
model = dict(vision_encoder=dict(drop_path_rate=0.3))
eval_freq = 5
