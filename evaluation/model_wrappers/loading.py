"""Load a local adapter or a model registered by MTEB."""

import importlib

LOCAL_ADAPTERS = {
    "vifclip": ("vifclip", "ViFCLIPEncoder"),
    "longviclip": ("longviclip", "LongViCLIPEncoder"),
    "languagebind": ("languagebind_video_huge_v1_5", "LanguageBindHugeEncoder"),
    "clip4clip": ("clip4clip", "CLIP4ClipEncoder"),
    "videoclip_xl": ("videoclip_xl", "VideoCLIPXLEncoder"),
    "internvideo2": ("internvideo2_stage2_1b", "InternVideo2Encoder"),
    "gve": ("gve", "GVEEncoder"),
    "gme": ("gme", "GMEEncoder"),
    "unite": ("unite", "UniteEncoder"),
    "vlm2vec": ("vlm2vec_v2", "VLM2VecEncoder"),
    "bge_vl": ("bge_vl", "BGEVLEncoder"),
    "umt": ("umt", "UMTEncoder"),
}

_REGISTERED_ADAPTERS = {
    "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct": "gme",
    "friedrichor/Unite-Base-Qwen2-VL-2B": "unite",
    "VLM2Vec/VLM2Vec-V2.0": "vlm2vec",
    "BAAI/BGE-VL-v1.5-mmeb": "bge_vl",
}


def load_model(args):
    adapter = args.adapter or _REGISTERED_ADAPTERS.get(args.model)
    if adapter is None:
        import mteb

        return mteb.get_model(args.model, device="cuda")
    folder, class_name = LOCAL_ADAPTERS[adapter]
    module = importlib.import_module(f".{folder}.encoder", __package__)
    encoder = getattr(module, class_name)
    if adapter == "longviclip":
        return encoder(args.model_path, device="cuda")
    return encoder(args.model_path, args.model, device="cuda")
