"""MTEB adapter for Searchium's CLIP4Clip WebVid-150k checkpoint."""

import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_pil_image
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

from ..clip_video_encoder import ClipVideoEncoder, prepare_model


MODEL_REVISION = "d2f89850fec28ac1e5cd27db2f0b76d7491e61ce"
WEIGHTS_SHA256 = "83729d626c0750ded22a497f92f91dcb3fb8b0da9b867256010a5ab91aed21bf"


class CLIP4ClipEncoder(ClipVideoEncoder):
    def __init__(self, model_dir=None, model_name="Searchium-ai/clip4clip-webvid150k", device="cuda", revision=None):
        if revision and revision != MODEL_REVISION:
            raise ValueError(f"The downloaded checkpoint uses revision {MODEL_REVISION}")
        if model_dir is None:
            from huggingface_hub import snapshot_download

            model_dir = snapshot_download("Searchium-ai/clip4clip-webvid150k", revision=MODEL_REVISION)
        prepare_model(model_dir, "model.safetensors", WEIGHTS_SHA256)
        self.device = device
        self.model = CLIPModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
        self.tokenizer = CLIPTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
        self.weights_sha256 = WEIGHTS_SHA256
        self.set_metadata(model_name, MODEL_REVISION, 77, 512, None)

    def encode_text(self, texts):
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        return self.model.get_text_features(**inputs.to(self.device))

    def encode_video(self, videos):
        embeddings = []
        for frames in videos:
            images = [to_pil_image(frame) for frame in frames]
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            frame_embeddings = self.model.get_image_features(**inputs)
            embeddings.append(F.normalize(frame_embeddings.float(), dim=-1).mean(dim=0))
        return torch.stack(embeddings)
