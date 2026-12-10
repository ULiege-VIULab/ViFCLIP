"""GVE embeddings with MTEB frames and the authors' end-of-document pooling."""

import hashlib
import os

import torch
import torch.nn.functional as F
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_implementations.gve_models import gve_3b
from mteb.models.modality_collators import FramesCollator
from mteb.types import OutputDType, PromptType
from tqdm.auto import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from ..clip_video_encoder import collate_rows, prepare_model

MODEL_NAME = "Alibaba-NLP/GVE-3B"
MODEL_REVISION = "2c2962d4bb1503b478b8a0d975d7b9fdcefbd3f3"
MODEL_FILES = {
    "model-00001-of-00002.safetensors": "f9413b71b9c461de5817cb7a3833c1c6993136e29d474ba7d6723a5262c03ab9",
    "model-00002-of-00002.safetensors": "2e716a3e7fe52f5e462b7ad4975b3a3e1e05bafa928fc25d3f2b65dd9c363350",
}


class GVEFramesCollator(FramesCollator):
    """Keep standard frame selection and carry its effective FPS to Qwen."""

    def __call__(self, rows):
        for row in rows:
            row["video_fps"] = self.num_frames / row["video"].metadata.duration_seconds
        return super().__call__(rows)


class GVEEncoder(AbsEncoder):
    num_frames = 8
    max_length = 8192
    # UVRB Section 4.1 and the official HF model-card video example.
    max_visual_tokens = 200

    def __init__(self, model_dir=None, model_name=MODEL_NAME, device="cuda"):
        path = str(model_dir or MODEL_NAME)
        revision = None if os.path.isdir(path) else MODEL_REVISION
        if os.path.isdir(path):
            for filename, digest in MODEL_FILES.items():
                prepare_model(path, filename, digest)
        self.weights_sha256 = hashlib.sha256("".join(MODEL_FILES.values()).encode()).hexdigest()
        self.device = device
        # Native Transformers loads the same checkpoint without the obsolete remote class.
        # FP32 parameters match the repository's native-weights + BF16-autocast policy.
        self.model, self.loading_info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, revision=revision, dtype=torch.float32, attn_implementation="sdpa",
            output_loading_info=True,
        )
        if any(self.loading_info.values()):
            raise ValueError(f"Incomplete GVE checkpoint load: {self.loading_info}")
        self.model.to(device).eval().requires_grad_(False)
        self.model.config.use_cache = False
        self.processor = AutoProcessor.from_pretrained(path, revision=revision, use_fast=True)
        self.processor.tokenizer.padding_side = "left"
        self.eod_id = self.processor.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.model_revision = MODEL_REVISION
        self.mteb_model_meta = gve_3b.model_copy(update={
            "loader": None, "name": model_name, "revision": MODEL_REVISION,
            "max_tokens": self.max_length, "use_instructions": True,
            "output_dtypes": OutputDType.FLOAT32,
        })

    def _prepare_inputs(self, batch, instruction=None):
        count = len(next(iter(batch.values())))
        conversations = []
        for index in range(count):
            content = []
            for modality in ("video", "image", "text"):
                if modality in batch:
                    item = {"type": modality}
                    if modality == "text":
                        item["text"] = batch["text"][index]
                    content.append(item)
            conversations.append([
                {"role": "system", "content": instruction or "You are a helpful assistant."},
                {"role": "user", "content": content},
            ])
        prompts = self.processor.apply_chat_template(
            conversations, tokenize=False, add_generation_prompt=True,
        )
        images = [image.convert("RGB") for image in batch.get("image", [])]
        processed = self.processor(
            text=prompts, images=images or None, videos=batch.get("video"),
            # Fast image processing fills min/max_pixels from the HF config,
            # overriding `size`. Explicit pixel bounds prevent that override.
            images_kwargs={"min_pixels": 4 * 28 * 28, "max_pixels": self.max_visual_tokens * 28 * 28},
            # The separate video processor honors `size`, not the image kwargs.
            videos_kwargs={"size": {"shortest_edge": 128 * 28 * 28, "longest_edge": self.max_visual_tokens * 28 * 28},
                           "do_sample_frames": False, "fps": batch.get("video_fps", 1.0)},
            padding=True, truncation=True, max_length=self.max_length - 1, return_tensors="pt",
        )
        for modality in ("image", "video"):
            grid = processed.get(f"{modality}_grid_thw")
            if grid is not None:
                merge = getattr(self.processor, f"{modality}_processor").merge_size
                spatial_tokens = grid[:, 1] * grid[:, 2] // merge**2
                if (spatial_tokens > self.max_visual_tokens).any():
                    raise ValueError(f"GVE {modality} exceeded the {self.max_visual_tokens}-token visual budget")
        # Append after truncation, like Alibaba's GVE processor, so pooling never loses EOD.
        ids = processed["input_ids"]
        processed["input_ids"] = torch.cat((ids, ids.new_full((count, 1), self.eod_id)), dim=1)
        mask = processed["attention_mask"]
        processed["attention_mask"] = torch.cat((mask, mask.new_ones((count, 1))), dim=1)
        return processed.to(self.device)

    @torch.inference_mode()
    def encode(self, inputs, *, task_metadata, hf_split, hf_subset, prompt_type=None, **kwargs):
        instruction = (self.get_instruction(task_metadata, prompt_type)
                       if prompt_type != PromptType.document and task_metadata is not None else None)
        if "video" in inputs.dataset.features:
            inputs.collate_fn = GVEFramesCollator(num_frames=self.num_frames)
        else:
            inputs.collate_fn = collate_rows
        embeddings = []
        for batch in tqdm(inputs, desc="Encoding", disable=not kwargs.get("show_progress_bar", True)):
            processed = self._prepare_inputs(batch, instruction=instruction)
            # The remote embedding class returns this base model's hidden states, without logits.
            output = self.model.model(**processed, use_cache=False, return_dict=True)
            embeddings.append(F.normalize(output.last_hidden_state[:, -1].float(), dim=-1).cpu())
        return torch.cat(embeddings).numpy()
