"""Sentence-bag subcaptions (config `use_subcaption_alignment`, `num_subcaptions`, `subcaption_max_sentences`).

All long captions of a video are split into sentences and pooled into a per-video bag. Each subcaption is
1..S sentences drawn from that bag and concatenated. The sampler is the one of the original implementation
(K merged texts of 1..S sentences, no single-sentence level) and draws the same texts and the same random stream.
"""
import random
import re

import torch

from dataset.annotations import pre_text

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text, min_words=2):
    """Split a raw caption (punctuation intact) into sentences; drops fragments below `min_words`."""
    if not isinstance(text, str):
        return []
    sentences = (s.strip() for s in _SENTENCE_END.split(text.strip()))
    return [s for s in sentences if len(s.split()) >= min_words]


def build_bag(ann, fields):
    """Deduplicated (case/whitespace-insensitive) sentences of all `fields`, in field order."""
    bag, seen = [], set()
    for field in fields:
        for sentence in split_sentences(ann.get(field)):
            key = " ".join(sentence.lower().split())
            if key not in seen:
                seen.add(key)
                bag.append(sentence)
    return bag


def sample_merged_texts(bag, k, max_sentences, min_sentences=2):
    """k texts of m ~ U[min_sentences, min(max_sentences, len(bag))] distinct sentences in random order.

    A bag smaller than `min_sentences` is used whole (a single-sentence bag is returned as is).
    With min_sentences=1 a draw of m=1 is one plain sentence.
    """
    assert 1 <= min_sentences <= max_sentences, "need 1 <= min sentences <= subcaption_max_sentences"
    texts = []
    for _ in range(max(k, 0)):
        m = random.randint(min_sentences, max(min_sentences, min(max_sentences, len(bag))))
        picked = random.sample(bag, min(m, len(bag)))
        texts.append(" ".join(picked))
    return texts


def sample_bag_subcaptions(ann, fields, k, max_sentences, fallback):
    """k subcaptions of 1..max_sentences sentences, already passed through `pre_text`.

    Always exactly k texts (the bag is sampled with replacement across texts), so the cross-GPU gathers need no
    padding. `fallback` (the sampled long caption) is the only sentence when no field yields one.
    """
    bag = build_bag(ann, fields) or [fallback]
    return [pre_text(text) for text in sample_merged_texts(bag, k, max_sentences, min_sentences=1)]


def subcaption_collate(batch):
    images = torch.stack([item[0] for item in batch])
    captions = [[item[1][j] for item in batch] for j in range(len(batch[0][1]) - 1)]  # 1 (single) or 2 (dual) lists
    flat, owner = [], []
    for i, item in enumerate(batch):
        flat += item[1][-1]
        owner += [i] * len(item[1][-1])
    idx = torch.as_tensor([item[2] for item in batch])
    return images, (*captions, flat, torch.tensor(owner)), idx
