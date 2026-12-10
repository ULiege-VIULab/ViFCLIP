"""Base config of the downstream retrieval fine-tuning (ViT-L/14); the dataset configs next to it set the data keys."""
from dataset.paths import *

# ========================= data ==========================
train_file = ["", "", "video"]
test_file = {}
test_types = []
is_paragraph_retrieval = False        # the captions of a video form one paragraph
flatten_caption_lists = False         # one training row per caption
trimmed30 = False                     # use the first 30 s of each video
num_workers = 7                       # per GPU

stop_key = None                       # None: the last epoch is the checkpoint
eval_freq = 1                         # evaluate every N epochs (0: only after the last)
min_train_video_found = 0.98          # pre-flight: minimum fraction of training videos found on disk

# ========================= input ==========================
num_frames = 12
num_frames_test = 12
global_batch_size = 256               # per-GPU batch = global_batch_size / world_size (0: use batch_size)
batch_size = 64                       # per GPU, used when global_batch_size = 0
batch_size_test = 32
max_txt_l = 134                       # set by presets.sh

inputs = dict(
    image_res=224,
    video_input=dict(
        num_frames="${num_frames}",
        sample_type="rand",
        num_frames_test="${num_frames_test}",
        sample_type_test="middle",
    ),
    batch_size=dict(image="${batch_size}", video="${batch_size}"),
    batch_size_test=dict(image="${batch_size_test}", video="${batch_size_test}"),
)

# ========================= model =========================
model = dict(
    model_cls="ViCLIP",
    local_vtc_loss=True,
    vision_encoder=dict(
        name="vit_l14",
        pretrained="CLIP-ViT-L/14",
        d_model=1024,
        kernel_size=1,
        center=True,
        drop_path_rate=0.3,           # set per dataset
        masking_prob=0.0,
        checkpoint_num=24,
        dropout=0.0,
        stratified_masking=False,
        use_frame_tokens=False,       # set by presets.sh
        num_frame_tokens=1,
        frame_token_attention="bidirectional",
        num_register_tokens=0,
    ),
    text_encoder=dict(
        pretrained="CLIP-ViT-L/14",
        name="vit_l14",
        d_model=768,
        vocab_size=49408,
        checkpoint_num=12,
        pe_stretch=dict(enable=True, keep_len=20, stretch_factor=2, freeze_base=True),  # must match max_txt_l
    ),
    requires_raw_text=True,
    embed_dim=768,
    temp=1 / 100.0,                   # overwritten by the checkpoint
    temp_min=1 / 100.0,
    freeze_text=False,
    multimodal=dict(enable=False),
)
use_inter_frame_attention = False
temporal_attention_layers = 2

criterion = dict(loss_weight=dict(vtc_short=1.0))

optimizer = dict(
    opt="adamW",
    lr=5e-6,
    opt_betas=[0.9, 0.999],
    weight_decay=0.02,
    max_grad_norm=-1,
    different_lr=dict(enable=False, module_names=[], lr=1e-5),
)
scheduler = dict(sched="cosine", epochs=7, min_lr_multi=0.01, warmup_epochs=1)

evaluate = False

amp_enable = True
memory_efficient_gelu = True          # same math, less memory
ddp_gradient_as_bucket_view = True    # same values, less memory
gradient_checkpointing = True
wandb = dict(enable=False, entity=None, project="finetune")        # opt in with `wandb.enable True wandb.entity <entity>`
dist_url = "env://"
device = "cuda"
mode = "ret"

output_dir = None
resume = False
debug = False                         # True: 20 steps per epoch
max_train_steps = 0                   # >0: steps per epoch (smoke tests)
log_freq = 20
seed = 42

save_latest = True
auto_resume = True                    # resume from ckpt_latest.pth of output_dir if present
pretrained_path = ""                  # the checkpoint to fine-tune

