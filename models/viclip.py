import logging

import torch
from torch import nn

from .clip.clip_vision import clip_joint_l14, clip_joint_b16
from .clip.clip_text import clip_text_l14, clip_text_b16
from .clip.temporal_attention import InterFrameAttention
from .losses import VTC_VTM_Loss

logger = logging.getLogger(__name__)


class ViCLIP(nn.Module):
    """ViCLIP dual encoder: CLIP video tower + CLIP text tower."""

    def __init__(self, config, is_pretrain=True):
        super(ViCLIP, self).__init__()

        self.config = config

        self.is_pretrain = is_pretrain
        self.vision_width = config.model.vision_encoder.d_model
        self.text_width = config.model.text_encoder.d_model
        self.embed_dim = config.model.embed_dim

        # create modules.
        self.vision_encoder = self.build_vision_encoder()
        self.text_encoder = self.build_text_encoder()

        self.temp = nn.parameter.Parameter(torch.ones([]) * config.model.temp)
        self.temp_min = config.model.temp_min

        # losses
        self.clip_loss = VTC_VTM_Loss(False)

        # Freeze weights
        self.freeze_text()

        if config.get("use_subcaption_alignment", False):
            assert config.model.vision_encoder.get("use_frame_tokens", False), "subcaption alignment needs frame tokens"
            assert config.model.get("requires_raw_text", False), "subcaption alignment needs raw text"
        self.num_register_tokens = config.model.vision_encoder.get("num_register_tokens", 0)
        assert not config.get("register_maxsim", False) or (
            self.num_register_tokens and config.get("use_subcaption_alignment", False)
        ), "register_maxsim needs num_register_tokens > 0 and use_subcaption_alignment"

        if config.get("use_inter_frame_attention", False):
            assert config.model.vision_encoder.get("use_frame_tokens", False), "inter-frame attention needs frame tokens"
            # 64-dim heads like the backbone (ViT-B: 12 heads, ViT-L: 16); the old fixed 12 heads cannot divide ViT-L's width 1024
            self.inter_frame_attention = InterFrameAttention(
                self.vision_width, layers=config.get("temporal_attention_layers", 2), heads=self.vision_width // 64)


    def freeze_text(self):
        """Freeze the text tower (all but the PE-stretch residual), or only the base positional embedding."""
        if self.config.model.freeze_text:
            for n, p in self.text_encoder.named_parameters():
                if "positional_embedding_res" not in n:
                    p.requires_grad = False
            return

        pe_cfg = self.config.model.text_encoder.get("pe_stretch", None) or {}
        if pe_cfg.get("freeze_base", False):
            for n, p in self.text_encoder.named_parameters():
                if n == "positional_embedding":
                    p.requires_grad = False

    def no_weight_decay(self):
        ret = {"temp"}
        ret.update(
            {"vision_encoder." + k for k in self.vision_encoder.no_weight_decay()}
        )
        ret.update(
            {"text_encoder." + k for k in self.text_encoder.no_weight_decay()}
        )

        return ret

    def forward(self, image, raw_text, idx, return_sims=False, raw_text_2=None, subcaptions=None, subcaption_owner=None):
        """Return the losses {loss_vtc_short, loss_vtc_long (if raw_text_2), loss_vtc_subcap (if subcaptions)}, or the similarities if return_sims."""
        self.clip_contrastive_temperature()

        registers = None
        if subcaptions is None:
            vision_embeds = self.encode_vision(image)
        elif self.num_register_tokens:  # (CLS, frame tokens, registers): the registers can join the MaxSim candidates in subcaption_loss
            vision_embeds, frame_tokens, registers = self.encode_vision(image, return_frame_tokens=True, return_registers=True)
        else:
            vision_embeds, frame_tokens = self.encode_vision(image, return_frame_tokens=True)
        text_embeds = self.encode_text(raw_text)
        if return_sims:
            sims = torch.nn.functional.normalize(vision_embeds, dim=-1) @ \
                  torch.nn.functional.normalize(text_embeds, dim=-1).transpose(0, 1)
            return sims

        # calculate loss

        # short-caption VTC loss
        loss_vtc_short = self.clip_loss.vtc_loss(
            vision_embeds,
            text_embeds,
            idx,
            self.temp,
            all_gather=True,
            local_loss=self.config.model.get("local_vtc_loss", True),
        )

        losses = dict(loss_vtc_short=loss_vtc_short)

        if raw_text_2 is not None:
            # long-caption VTC loss: same video embedding and same idx, so the long caption is a second
            # positive of the video (get_mask treats same-idx rows as positives), never a negative
            text_embeds_long = self.encode_text(raw_text_2)
            loss_vtc_long = self.clip_loss.vtc_loss(
                vision_embeds,
                text_embeds_long,
                idx,
                self.temp,
                all_gather=True,
                local_loss=self.config.model.get("local_vtc_loss", True),
            )
            weight_long = self.config.criterion.loss_weight.get("vtc_long", 1.0)
            losses["loss_vtc_long"] = weight_long * loss_vtc_long

        if subcaptions is not None:
            losses["loss_vtc_subcap"] = self.subcaption_loss(
                frame_tokens, subcaptions, subcaption_owner, idx, registers=registers)

        return losses

    def encode_subcaptions(self, texts):
        device = next(self.text_encoder.parameters()).device
        tokens = self.text_encoder.tokenize(texts, context_length=self.config.max_txt_l).to(device)
        return self.text_encoder(tokens, return_embed=True)[1]  # [N, D] global (EOT) embedding, already projected

    def subcaption_loss(self, frame_tokens, subcaptions, owner, idx, registers=None):
        text_embeds = self.encode_subcaptions(subcaptions)
        if hasattr(self, "inter_frame_attention"):
            frame_tokens = self.inter_frame_attention(frame_tokens)  # frame tokens attend across time
        frame_tokens = frame_tokens @ self.vision_encoder.proj # same projector as [CLS] token, so frame tokens and [CLS] token are in the same space
        if self.config.get("register_maxsim", False):
            frame_tokens = torch.cat([registers @ self.vision_encoder.proj, frame_tokens], dim=1)  # the registers are more MaxSim candidates [B, R + ..., D]
        weight = self.config.criterion.loss_weight.get("vtc_subcap", 1.0)
        loss = self.clip_loss.filip_loss(
            frame_tokens, text_embeds, idx[owner.to(idx.device)], idx, self.temp,
            num_rows=idx.shape[0] * self.config.get("num_subcaptions", 3),
        )
        return weight * loss

    def encode_vision(self, image, test=False, return_frame_tokens=False, return_registers=False):
        """Encode a video batch [B,T,C,H,W] (or images [B,C,H,W]) into [B,D] embeddings."""
        if image.ndim == 5:
            image = image.permute(0, 2, 1, 3, 4).contiguous()
        else:
            image = image.unsqueeze(2)
        register_kw = {"return_registers": True} if return_registers else {}

        if not test and self.config.model.vision_encoder.masking_prob > 0.0:
            return self.vision_encoder(
                image, masking_prob=self.config.model.vision_encoder.masking_prob,
                stratified_masking=self.config.model.vision_encoder.get("stratified_masking", False),
                return_frame_tokens=return_frame_tokens, **register_kw,
            )

        return self.vision_encoder(image, return_frame_tokens=return_frame_tokens, **register_kw)

    def encode_text(self, text):
        """Tokenize a list of captions and encode them into [B,D] embeddings."""
        device = next(self.text_encoder.parameters()).device
        text = self.text_encoder.tokenize(
            text, context_length=self.config.max_txt_l
        ).to(device)
        text_embeds = self.text_encoder(text)
        return text_embeds

    @torch.no_grad()
    def clip_contrastive_temperature(self):
        """Clamp the learnable temperature to its minimum."""
        self.temp.clamp_(min=self.temp_min)

    def build_vision_encoder(self):
        """Build the CLIP vision encoder named in the config."""
        encoder_name = self.config.model.vision_encoder.name
        logger.info(f'vision encoder name: {encoder_name}')

        # Frame-tokens are off unless explicitly enabled in the config.
        frame_token_kwargs = dict(
            use_frame_tokens=self.config.model.vision_encoder.get("use_frame_tokens", False),
            num_frame_tokens=self.config.model.vision_encoder.get("num_frame_tokens", 1),
            frame_token_attention=self.config.model.vision_encoder.get("frame_token_attention", "bidirectional"),
            num_register_tokens=self.config.model.vision_encoder.get("num_register_tokens", 0),
        )
        if encoder_name == "vit_l14":
            vision_encoder = clip_joint_l14(
                pretrained=self.config.model.vision_encoder.pretrained,
                input_resolution=self.config.inputs.image_res,
                kernel_size=self.config.model.vision_encoder.kernel_size,
                center=self.config.model.vision_encoder.center,
                num_frames=self.config.inputs.video_input.num_frames,
                drop_path=self.config.model.vision_encoder.drop_path_rate,
                checkpoint_num=self.config.model.vision_encoder.checkpoint_num,
                **frame_token_kwargs,
            )
        elif encoder_name == "vit_b16":
            vision_encoder = clip_joint_b16(
                pretrained=self.config.model.vision_encoder.pretrained,
                input_resolution=self.config.inputs.image_res,
                kernel_size=self.config.model.vision_encoder.kernel_size,
                center=self.config.model.vision_encoder.center,
                num_frames=self.config.inputs.video_input.num_frames,
                drop_path=self.config.model.vision_encoder.drop_path_rate,
                checkpoint_num=self.config.model.vision_encoder.checkpoint_num,
                **frame_token_kwargs,
            )
        else:
            raise ValueError(f"Not implemented: {encoder_name}")
        return vision_encoder

    def build_text_encoder(self):
        """Build the CLIP text encoder named in the config."""
        encoder_name = self.config.model.text_encoder.name
        logger.info(f'text encoder name: {encoder_name}')
        pe_stretch = self.config.model.text_encoder.get("pe_stretch", None)
        if pe_stretch is not None and not pe_stretch.get("enable", False):
            pe_stretch = None
        if encoder_name == "vit_l14":
            text_encoder = clip_text_l14(
                pretrained=self.config.model.text_encoder.get("pretrained", True),
                embed_dim=self.config.model.text_encoder.d_model,
                context_length=self.config.max_txt_l,
                vocab_size=self.config.model.text_encoder.vocab_size,
                checkpoint_num=self.config.model.text_encoder.get("checkpoint_num", 0),
                pe_stretch=pe_stretch,
            )
        elif encoder_name == "vit_b16":
            text_encoder = clip_text_b16(
                pretrained=self.config.model.text_encoder.get("pretrained", True),
                embed_dim=self.config.model.text_encoder.d_model,
                context_length=self.config.max_txt_l,
                vocab_size=self.config.model.text_encoder.vocab_size,
                checkpoint_num=self.config.model.text_encoder.get("checkpoint_num", 0),
                pe_stretch=pe_stretch,
            )
        else:
            raise ValueError(f"Not implemented: {encoder_name}")

        return text_encoder

    def get_text_encoder(self):
        """Return the text encoder."""
        encoder = self.text_encoder
        return encoder.bert if hasattr(encoder, "bert") else encoder
