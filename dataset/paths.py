import os as __os

# Data locations come from environment variables (see scripts/env.sh):
#   VL_DATA_DIR       data root (default: ./data, relative to the directory the job is started from)
#   VL_DATASET_STORE  root of the dataset store: InternVid clips and captions, retrieval benchmarks (default: $VL_DATA_DIR/datasets)
data_dir = __os.environ.get("VL_DATA_DIR", "data")

# Shared, read-only dataset store: InternVid-10M-FLT clips and captions and the retrieval benchmarks.
dataset_store = __os.environ.get("VL_DATASET_STORE", __os.path.join(data_dir, "datasets"))


def __store(*parts):
    return __os.path.join(dataset_store, *parts)


# ============== pretraining datasets=================
# Every entry is [annotation file, media root, "video"].
available_corpus = dict(
    # InternVid-10M-FLT with the MVC captions: Arrow file built next to the MVC download
    # (MVC/data/internvid_10m_flt_all_captions.json) and the clips (`<ytid>_<start>_<end>.mp4`), see DATA.md.
    # Set VL_INTERNVID_ANNO / VL_INTERNVID_VIDEOS if your files are elsewhere.
    internvid_10m_flt=[
        __os.environ.get("VL_INTERNVID_ANNO", __store("InternVid", "MVC", "data", "internvid_10m_flt_all_captions.arrow")),
        __os.environ.get("VL_INTERNVID_VIDEOS", __store("InternVid", "videos")),
        "video",
    ],
)

# composed datasets.
available_corpus["viclip"] = [
    available_corpus["internvid_10m_flt"],
]

# ============== for validation =================
# Retrieval evaluation sets: [annotation file, video root, "video"].
available_corpus["msrvtt_1k_test"] = [
    __store("WebVid", "anno_downstream", "msrvtt_test1k.json"),
    __store("WebVid", "msrvtt_2fps_224"),
    "video",
]
available_corpus["didemo_ret_test"] = [
    __store("didemo", "didemo_ret_test_2_missing_files.json"),
    __store("didemo", "videos"),
    "video",
]
available_corpus["anet_ret_val"] = [
    __store("activitynet", "anet_ret_val_1.json"),
    __store("activitynet", "videos_reencoded"),
    "video",
]
available_corpus["msvd_ret_test"] = [
    __store("MSVD", "msvd_ret_test.json"),
    __store("MSVD", "YouTubeClips"),
    "video",
]
available_corpus["lsmdc_ret_test"] = [
    __store("WebVid", "anno_downstream", "LSMDC16_challenge_1000_publictest.json"),
    __store("WebVid", "anno_downstream"),  # LSMDC videos are license-gated: place them in this directory yourself
    "video",
]

available_corpus["dream1k_test"] = [
    __store("DREAM-1K", "metadata_viclip_format.json"),
    __store("DREAM-1K", "DREAM-1K_videos"),
    "video",
]
# Event-level variant: `caption` is a list of per-event sentences; each event is its own retrieval
# query, all mapped to the same video (dataset/caption_dataset.py::build_data_multi_txt_gt).
available_corpus["dream1k_events_test"] = [
    __store("DREAM-1K", "metadata_viclip_format_events.json"),
    __store("DREAM-1K", "DREAM-1K_videos"),
    "video",
]

# --- detailed / fine-grained retrieval ---
available_corpus["carebench_temporal"] = [        # CaReBench Temporal (CARE-T)
    __store("CaReBench", "temporal_captions_only.json"),
    __store("CaReBench", "videos"),
    "video",
]
# Shot2Story whole-video (Shot2Story-W): whole-video captions.
available_corpus["shot2story_whole_test"] = [
    __store("shorts2story", "annotations_20k", "20k_test_whole_caption_only.json"),
    __store("shorts2story", "collation_final_videos_20k"),
    "video",
]
