"""Local UVRB dataset construction and task definitions."""

import hashlib
import json
from pathlib import Path

# Query instructions from UVRB Appendix A.2, Table 5 (arXiv:2510.27571v1).
# Additional locally staged datasets have no instruction specified in that table.
UVRB_QUERY_PROMPTS = {
    "MSRVTT": "Find the clip that corresponds to the described scene in the given video.",
    "DiDeMo": "Find a video that includes the following described scenes.",
    "CRB-G": "Find the video according to the general text description.",
    "CRB-S": "Find the video according to the spatial description.",
    "VDC-O": "Find the video according to the object description.",
    "CRB-T": "Find the video according to the temporal description.",
    "CMRB": "Find the video according to the camera motion description.",
    "DREAM-E": "Find the video according to the text description.",
    "LoVR-TH": "Find the video according to text description about video theme information.",
    "PEV-K": "Find the video according to the text description of a series of keywords.",
    "LoVR-V": "Find the long video according to the long text description.",
    "VDC-D": "Find the video according to the detailed text description.",
}


UVRB_TASKS = {
    "CMRB": "recall_at_10",
    "CRB-G": "recall_at_1",
    "CRB-S": "recall_at_1",
    "CRB-T": "recall_at_1",
    "DREAM-E": "recall_at_1",
    "DiDeMo": "recall_at_1",
    "LoVR-TH": "recall_at_10",
    "LoVR-V": "recall_at_1",
    "MSRVTT": "recall_at_1",
    "PEV-K": "recall_at_1",
    "VDC-D": "recall_at_1",
    "VDC-O": "recall_at_1",
}


def load_uvrb(task, data_dir, dataset_name):
    """Populate an MTEB retrieval task from a UVRB dataset's JSONL files."""
    from datasets import Dataset, Features, Value, Video

    data_dir = Path(data_dir).expanduser().resolve(strict=True)
    records = {}
    digest = hashlib.sha256()
    for name in ("queries", "corpus", "instances"):
        path = data_dir / "jsonl" / f"{name}.jsonl"
        content = path.read_bytes()
        digest.update(name.encode() + b"\0" + content)
        records[name] = [json.loads(line) for line in content.splitlines() if line.strip()]

    queries, corpus, instances = (records[name] for name in ("queries", "corpus", "instances"))
    if len(queries) != len(instances):
        raise ValueError(f"{dataset_name}: queries and instances have different lengths")
    corpus_ids = [str(row["id"]) for row in corpus]
    video_paths = [data_dir / "videos" / row["video"] for row in corpus]

    main_score = UVRB_TASKS[dataset_name]
    query_features = {"id": Value("string"), "text": Value("string")}
    query_rows, relevant_docs = [], {}
    for index, (query, instance) in enumerate(zip(queries, instances)):
        positives = [str(doc_id) for doc_id in instance["pos"]]
        # Repeated query IDs denote separate rows and different positive videos.
        query_id = f"query-{index}"
        query_rows.append({"id": query_id, "text": query["text"]})
        relevant_docs[query_id] = {doc_id: 1 for doc_id in positives}

    task.dataset = {"default": {"test": {
        "queries": Dataset.from_list(query_rows, features=Features(query_features)),
        "corpus": Dataset.from_dict(
            {"id": corpus_ids, "video": [str(path) for path in video_paths]},
            features=Features({"id": Value("string"), "video": Video()}),
        ),
        "relevant_docs": relevant_docs,
        "top_ranked": None,
    }}}
    split = task.dataset["default"]["test"]
    task.data_loaded = True
    task.metadata = task.metadata.model_copy(update={
        "name": f"UVRB{dataset_name.replace('-', '')}T2V",
        "description": f"UVRB-derived {dataset_name} t2v retrieval using local annotations.",
        "dataset": {"path": "Alibaba-NLP/UVRB", "revision": f"sha256:{digest.hexdigest()}"},
        "category": "t2v",
        "modalities": ["text", "video"],
        "prompt": UVRB_QUERY_PROMPTS[dataset_name],
        "main_score": main_score,
        "adapted_from": ["MSRVTTT2V"] if dataset_name == "MSRVTT" else None,
    })
    return {
        "path": "Alibaba-NLP/UVRB", "query_rows": len(split["queries"]), "corpus_rows": len(split["corpus"]),
        "direction": "t2v",
        "original_unique_query_ids": len({str(row["id"]) for row in queries}),
        "query_id_policy": "one query per aligned query/instance row",
        "source_query_rows": len(queries), "source_corpus_rows": len(corpus),
        "dataset": dataset_name, "query_modalities": ["text"],
        "candidate_mode": "all",
        "annotations_sha256": digest.hexdigest(),
    }
