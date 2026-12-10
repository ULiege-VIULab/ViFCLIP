"""Memory-mapped Arrow pretraining datasets, adapted from UMT.

Original captions are the default. UMT's generated-caption sampling is opt-in.
"""
import logging
import os
import random

from dataset.base_dataset import ImageVideoBaseDataset
from dataset.sentence_bag import sample_bag_subcaptions
from dataset.annotations import pre_text
from dataset.video_utils import read_frames_decord

logger = logging.getLogger(__name__)


DUAL_CAPTION_FIELDS = (
    "original_internvid", "denoised_detailed_tarsier", "tarsier_activity",
    "tarsier_summary", "qwen3vl_activity",
    "denoised_detailed_qwen", "pos1", "pos2",
)
DUAL_SHORT_POOL = ("original_internvid", "tarsier_activity", "tarsier_summary", "qwen3vl_activity")
DUAL_LONG_POOL = ("denoised_detailed_tarsier", "denoised_detailed_qwen", "pos1", "pos2")


class PyArrowImgTxtRetTrainDataset(ImageVideoBaseDataset):
    media_type = "image"

    def __init__(self, ann_file, transform,
                 num_epochs=1, caption_sampling="original",
                 dual_short_field="original_internvid", dual_long_field="denoised_detailed_tarsier",
                 dual_random_fields=False, num_subcaptions=None, subcaption_max_sentences=3):
        super().__init__()
        self.media_type = "video" if len(ann_file) == 3 and ann_file[2] == "video" else "image"
        self.label_file, self.data_root = ann_file[:2]
        if caption_sampling not in ("original", "umt", "dual"):
            raise ValueError(f"Unknown Arrow caption sampling: {caption_sampling}")
        if caption_sampling == "dual":
            for field in (dual_short_field, dual_long_field):
                if field not in DUAL_CAPTION_FIELDS:
                    raise ValueError(
                        f"Unknown dual-caption field: {field!r}. "
                        f"Must be one of {DUAL_CAPTION_FIELDS}"
                    )
        if num_epochs <= 0:
            raise ValueError("num_epochs must be positive")
        self.caption_sampling = caption_sampling
        self.dual_short_field = dual_short_field
        self.dual_long_field = dual_long_field
        self.dual_random_fields = dual_random_fields
        self.num_subcaptions = num_subcaptions
        self.subcaption_max_sentences = subcaption_max_sentences
        self._open_arrow()
        missing = {self.media_type, "original_internvid"} - self.arrow_columns.keys()
        if missing:
            raise ValueError(f"Missing Arrow columns: {sorted(missing)}")
        self.num_examples = self.arrow_table.num_rows
        self._indices = None
        if num_epochs < 1:
            self._indices = random.Random(42).sample(
                range(self.num_examples), int(num_epochs * self.num_examples)
            )
            self.num_examples = len(self._indices)
        if not self.num_examples:
            raise ValueError("Arrow training dataset is empty")
        self.transform = transform

    def _open_arrow(self):
        import pyarrow as pa

        self.arrow_source = pa.memory_map(self.label_file, "r")
        self.arrow_table = pa.ipc.open_file(self.arrow_source).read_all()
        self.arrow_columns = {
            name: self.arrow_table[name] for name in self.arrow_table.column_names
        }

    def __getstate__(self):
        # Spawned workers reopen the mapping instead of pickling a whole table.
        state = self.__dict__.copy()
        for key in ("arrow_source", "arrow_table", "arrow_columns"):
            state.pop(key, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open_arrow()

    def _value(self, column, index, default=None):
        values = self.arrow_columns.get(column)
        if values is None:
            return default
        value = values[index].as_py()
        return default if value is None else value

    def get_anno(self, index):
        if self._indices is not None:
            index = self._indices[index]
        filename = self._value(self.media_type, index)
        return {
            "image": os.path.join(self.data_root, filename),
            "original_internvid": self._value("original_internvid", index),
            "denoised_detailed_tarsier": self._value("denoised_detailed_tarsier", index),
            "tarsier_activity": self._value("tarsier_activity", index),
            "tarsier_summary": self._value("tarsier_summary", index),
            "qwen3vl_activity": self._value("qwen3vl_activity", index),
            "denoised_detailed_qwen": self._value("denoised_detailed_qwen", index),
            "pos1": self._value("pos1", index),
            "pos2": self._value("pos2", index),
            "positives": [self._value("pos1", index), self._value("pos2", index)],
        }

    def __len__(self):
        return self.num_examples

    def _caption(self, ann, raw=False):
        if self.caption_sampling == "original":
            caption = ann["original_internvid"]

        else:
            # Preserve UMT's short/original pool and 50% corrected-caption draw.
            choices = [ann["original_internvid"], ann["tarsier_activity"], ann["tarsier_summary"],
                       ann["qwen3vl_activity"], ann["positives"][0]]
            choices = [x for x in choices if isinstance(x, str) and x.strip()]
            if not choices:
                raise ValueError("No usable captions in Arrow row")
            caption = random.choice(choices)
            if random.random() < 0.5:
                corrected = [ann["denoised_detailed_tarsier"],
                             ann["denoised_detailed_qwen"], ann["positives"][1]]
                corrected = [x for x in corrected if isinstance(x, str) and x.strip()]
                if corrected:
                    caption = random.choice(corrected)
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("No usable caption in Arrow row")
        if raw:  # punctuation is needed to cut subcaptions; pre_text strips it
            return caption
        caption = pre_text(caption)
        if self.caption_sampling == "umt" and len(caption.split()) > 300:
            raise ValueError("UMT sampled caption exceeds 300 words")
        return caption

    def _caption_pair(self, ann, raw=False):
        """Two captions for one video, for dual-caption training (two VTC
        losses per iteration against the same video embedding, see
        models/viclip.py::ViCLIP.forward). Which fields are used as the
        short (raw_text) / long (raw_text_2) caption is config-driven --
        see self.dual_short_field / self.dual_long_field.
        """
        if self.dual_random_fields:
            short_choices = [f for f in DUAL_SHORT_POOL if isinstance(ann[f], str) and ann[f].strip()]
            long_choices = [f for f in DUAL_LONG_POOL if isinstance(ann[f], str) and ann[f].strip()]
            if not short_choices or not long_choices:
                raise ValueError("No usable caption for dual random-field sampling in Arrow row")
            short_field, long_field = random.choice(short_choices), random.choice(long_choices)
        else:
            short_field, long_field = self.dual_short_field, self.dual_long_field
        caption, caption_2 = ann[short_field], ann[long_field]
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"No usable {short_field} in Arrow row")
        if not isinstance(caption_2, str) or not caption_2.strip():
            raise ValueError(f"No usable {long_field} in Arrow row")
        if raw:  # punctuation is needed to cut subcaptions; pre_text strips it
            return caption, caption_2, long_field
        return pre_text(caption), pre_text(caption_2)

    def _subcaptions(self, ann, fallback):
        """num_subcaptions texts of 1..subcaption_max_sentences sentences from the pooled long captions of the video
        (dataset/sentence_bag.py); `fallback` is the raw sampled caption, used when the bag is empty."""
        return sample_bag_subcaptions(
            ann, DUAL_LONG_POOL, self.num_subcaptions, self.subcaption_max_sentences, fallback=fallback)

    def __getitem__(self, index):
        error = None
        for _ in range(self.num_tries or 3):
            try:
                ann = self.get_anno(index)
                image, loaded_index = self.load_and_transform_media_data(index, ann["image"])
                # Video retries can select a replacement. Caption and ID must
                # refer to the video actually returned by the shared reader.
                if loaded_index != index:
                    ann = self.get_anno(loaded_index)
                if self.caption_sampling == "dual":
                    if self.num_subcaptions:  # subcaptions come from the sentence bag of the long captions
                        short, long, _ = self._caption_pair(ann, raw=True)
                        return image, (pre_text(short), pre_text(long), self._subcaptions(ann, long)), loaded_index
                    return image, self._caption_pair(ann), loaded_index
                if self.num_subcaptions:
                    raw = self._caption(ann, raw=True)
                    return image, (pre_text(raw), self._subcaptions(ann, raw)), loaded_index
                return image, self._caption(ann), loaded_index
            except Exception as exc:
                error = exc
                logger.warning("Failed Arrow sample %s: %s", index, exc)
                index = random.randrange(len(self))
        raise RuntimeError("Could not load a valid Arrow training sample") from error


class PyArrowVidTxtRetTrainDataset(PyArrowImgTxtRetTrainDataset):
    media_type = "video"

    def __init__(self, ann_file, transform, num_frames=4,
                 video_reader_num_threads=1, sample_type="rand", num_tries=3,
                 is_paragraph_retrieval=False,
                 repeat_kinetics=1, num_epochs=1, caption_sampling="original",
                 dual_short_field="original_internvid", dual_long_field="denoised_detailed_tarsier",
                 dual_random_fields=False, num_subcaptions=None, subcaption_max_sentences=3):
        super().__init__(ann_file, transform,
                         num_epochs=num_epochs, caption_sampling=caption_sampling,
                         dual_short_field=dual_short_field, dual_long_field=dual_long_field,
                         dual_random_fields=dual_random_fields, num_subcaptions=num_subcaptions,
                         subcaption_max_sentences=subcaption_max_sentences)
        self.num_frames = num_frames
        self.video_reader = read_frames_decord
        self.video_reader_num_threads = video_reader_num_threads
        self.sample_type = sample_type
        self.num_tries = num_tries
        self.is_paragraph_retrieval = is_paragraph_retrieval
        if is_paragraph_retrieval:
            raise ValueError("not implemented")
