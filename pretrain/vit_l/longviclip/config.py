from dataset.paths import *

# ========================= data ==========================
train_corpus = "internvid_10m_flt"
train_file = "${available_corpus[${train_corpus}]}"
test_file = dict(msrvtt_1k_test=available_corpus["msrvtt_1k_test"])    # validation at the end of every epoch: MSR-VTT 1k-A only
test_types = ["msrvtt_1k_test"]

caption_sampling = "dual"

random_dual_fields = True

use_subcaption_alignment = False             # frame-token / long-caption subcaption loss (needs use_frame_tokens)
num_subcaptions = 3                          # K: subcaptions per video, each 1..subcaption_max_sentences sentences of the pooled long captions (dataset/sentence_bag.py)
subcaption_max_sentences = 3                 # S: a subcaption concatenates 1..S random sentences of the bag; e.g. OVERRIDES: use_subcaption_alignment True num_subcaptions 12 subcaption_max_sentences 3

register_maxsim = False             # True: the register tokens are more candidates of the subcaption MaxSim (needs model.vision_encoder.num_register_tokens > 0)

use_inter_frame_attention = False            # residual attention across a video's frame tokens before the subcaption loss
temporal_attention_layers = 2
num_workers = 6

stop_key = "msrvtt_1k_test/"

# ========================= input ==========================
num_frames = 8
num_frames_test = 8
batch_size = 128                              # per GPU; effective = x world_size (8 nodes x 4 GPUs -> 4096, see run.sh)
batch_size_test = 64
max_txt_l = 134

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
    # The other data-layer change: tell the training loop to expect (and
    # unpack) two raw-caption lists per batch instead of one. False/absent
    # (every other config) keeps the original single-caption contract.
    dual_caption=True,
    vision_encoder=dict(
        name="vit_l14",
        pretrained="CLIP-ViT-L/14",
        d_model=1024,
        kernel_size=1,
        center=True,
        drop_path_rate=0.1,
        masking_prob=0.5,
        checkpoint_num=24, # -- 1 checkpoint per transormer layer/block
        dropout=0.0,
        stratified_masking=False,
        use_frame_tokens=False,
        num_frame_tokens=1,
        frame_token_attention="bidirectional",  # or "unidirectional"
        num_register_tokens=0,  # R>0: R learnable register tokens (no position) that read every token except each other and are read by all; needs use_frame_tokens
    ),
    text_encoder=dict(
        pretrained="CLIP-ViT-L/14",
        name="vit_l14",
        d_model=768,
        vocab_size=49408,
        checkpoint_num=12, # -- 1 checkpoint per transormer layer/block
        pe_stretch=dict(enable=True, keep_len=20, stretch_factor=2, freeze_base=True),
    ),
    requires_raw_text=True,
    embed_dim=768,
    temp=1 / 100.0,
    temp_min=1 / 100.0,
    freeze_text=False,
    multimodal=dict(enable=False),
)

# Weight of each VTC loss (models/viclip.py::ViCLIP.forward): vtc_short is never multiplied (loss_vtc_short is
# unweighted, the key only registers the meter in tasks/pretrain.py); vtc_long and vtc_subcap are.
criterion = dict(loss_weight=dict(vtc_short=1.0, vtc_long=1.0, vtc_subcap=1.0, cos=0.0))

optimizer = dict(
    opt="adamW",
    lr=2e-4,
    opt_betas=[0.9, 0.98],
    weight_decay=0.2,
    max_grad_norm=-1,
    different_lr=dict(enable=True, module_names=["text_encoder"], lr=4e-5),
)
scheduler = dict(sched="cosine", epochs=10, min_lr_multi=0.01, warmup_epochs=0.5)

evaluate = False

amp_enable = True
gradient_checkpointing = True

wandb = dict(enable=False, entity=None, project="pretrain")        # Weights & Biases: opt in with `wandb.enable True wandb.entity <entity>`
dist_url = "env://"
device = "cuda"
mode = "pt"

output_dir = None
resume = False
debug = False
log_freq = 50
seed = 42

save_latest = True
auto_resume = False
pretrained_path = ""

