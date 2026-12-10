from dataset.annotations import pre_text
from os.path import basename
import numpy as np

from dataset.base_dataset import ImageVideoBaseDataset
from dataset.annotations import load_anno
from dataset.video_utils import read_frames_decord
import logging

logger = logging.getLogger(__name__)


class VidTxtRetTrainDataset(ImageVideoBaseDataset):
    media_type = "video"

    def __init__(
            self, ann_file, transform, num_frames=4, sample_type="rand", num_tries=3,
            is_paragraph_retrieval=False, trimmed30=False, flatten_caption_lists=False
    ):
        super().__init__()
        self.anno_list = load_anno(ann_file)
        self.transform = transform
        # one match id (= positive set) per video, in order of first appearance
        self.match_ids = {}
        n = 0
        for ann in self.anno_list:
            key = basename(ann["image"])
            if key not in self.match_ids:
                self.match_ids[key] = n
                n += 1

        self.num_frames = num_frames
        self.video_reader = read_frames_decord
        self.sample_type = sample_type
        self.num_tries = num_tries
        self.is_paragraph_retrieval = is_paragraph_retrieval
        self.trimmed30 = trimmed30
        if trimmed30:
            logger.info("Trimming the video, only use the first 30s")

        assert not (is_paragraph_retrieval and flatten_caption_lists), \
            "paragraph retrieval (join the caption list) and flatten_caption_lists (one row per caption) are exclusive"
        if is_paragraph_retrieval:
            self.anno_list = preprocess_para_retrieval_data(self.anno_list)
        if flatten_caption_lists:
            # One row per caption, e.g. MSVD (~40 captions/video). match_ids was built from the
            # video path above, so all captions of a video keep the same idx (= positives, never negatives).
            self.anno_list = flatten_caption_list_data(self.anno_list)

    def __len__(self):
        return len(self.anno_list)

    def __getitem__(self, index):
        try:
            ann = self.anno_list[index]
            image, index = self.load_and_transform_media_data(index, ann["image"])
            caption = pre_text(ann["caption"])
            key = basename(ann["image"])
            return image, caption, self.match_ids[key]
        except Exception as e:
            index = np.random.randint(0, len(self))
            return self.__getitem__(index)


class VidTxtRetEvalDataset(ImageVideoBaseDataset):
    media_type = "video"

    def __init__(
            self, ann_file, transform, num_frames=4, sample_type="rand", num_tries=1,
            is_paragraph_retrieval=False, trimmed30=False,
    ):
        super().__init__()
        self.raw_anno_list = load_anno(ann_file)
        self.transform = transform

        self.num_frames = num_frames
        self.video_reader = read_frames_decord
        self.sample_type = sample_type
        self.num_tries = num_tries
        self.is_paragraph_retrieval = is_paragraph_retrieval
        self.trimmed30 = trimmed30
        if trimmed30:
            logger.info("Trimming the video, only use the first 30s")

        if is_paragraph_retrieval:
            self.anno_list = preprocess_para_retrieval_data(self.raw_anno_list)
        self.build_data()

    def build_data(self):
        """each video may have multiple ground_truth texts (a caption list), e.g. MSR-VTT and MSVD"""
        self.text = []
        self.image = []
        self.txt2img = {}
        self.img2txt = {}
        txt_id = 0
        for img_id, ann in enumerate(self.raw_anno_list):
            self.image.append(ann["image"])
            self.img2txt[img_id] = []
            _captions = ann["caption"] \
                if isinstance(ann["caption"], list) else [ann["caption"], ]
            for caption in _captions:
                self.text.append(pre_text(caption))
                self.img2txt[img_id].append(txt_id)
                self.txt2img[txt_id] = img_id
                txt_id += 1
        self.anno_list = [dict(image=e) for e in self.image]

    def __len__(self):
        return len(self.anno_list)

    def __getitem__(self, index):
        ann = self.anno_list[index]
        image, index = self.load_and_transform_media_data(index, ann["image"])
        return image, index


def preprocess_para_retrieval_data(anno_list):
    processed_anno_list = []
    for d in anno_list:
        caption = d.pop("caption")
        # a caption that is already one string (e.g. ActivityNet train, whose sentences are pre-joined)
        # must stay as is: " ".join("abc") would give "a b c"
        d["caption"] = " ".join(caption) if isinstance(caption, (list, tuple)) else caption
        processed_anno_list.append(d)
    return processed_anno_list


def flatten_caption_list_data(anno_list):
    """[{video, caption: [c1, c2, ...]}, ...] -> one row per caption (str captions pass through)."""
    flat = []
    for d in anno_list:
        captions = d["caption"] if isinstance(d["caption"], (list, tuple)) else [d["caption"]]
        for caption in captions:
            row = dict(d)
            row["caption"] = caption
            flat.append(row)
    return flat


