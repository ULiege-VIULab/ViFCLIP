# Data

## Pretraining: InternVid-10M-FLT with MVC captions

Set `VL_DATASET_STORE` to the directory that holds your datasets and create this layout:

```text
$VL_DATASET_STORE/InternVid/
|-- videos/                                          # clips of InternVid-10M-FLT
`-- MVC/data/
    |-- internvid_10m_flt_all_captions.json          # MVC captions (downloaded)
    `-- internvid_10m_flt_all_captions.arrow         # built below
```

1. **Videos.** Download the clips of [InternVid-10M-FLT](https://huggingface.co/datasets/OpenGVLab/InternVid) into
   `$VL_DATASET_STORE/InternVid/videos/`.

2. **Captions.** Download the [MVC captions](https://huggingface.co/datasets/rvandeghen/MVC):

   ```bash
   hf download rvandeghen/MVC --repo-type dataset --local-dir $VL_DATASET_STORE/InternVid/MVC
   ```

3. **Arrow annotation.** Convert the MVC JSON into the Arrow file read by the training code. The columns keep the MVC key names
   ([Captions](#captions)), and only the videos present in `videos/` are kept, so the annotation matches the clips you
   downloaded:

   ```bash
   python preprocess/json_to_arrow.py
   ```

   It reads and writes the files of the layout above (use `--src`, `--out` and `--videos` for other locations, and
   `--no-clip-check` to keep every record). The `video` names must equal the clip file names
   (`<ytid>_<start>_<end>.mp4`); the script stops if none matches.

4. **Train** on InternVid-10M-FLT:

   ```bash
   sbatch pretrain/vit_b/vifclip/run.sh
   ```

Files stored elsewhere: set `VL_INTERNVID_ANNO` (the `.arrow` file) and `VL_INTERNVID_VIDEOS` (the clips folder).

## Captions

Each video has 4 short and 4 long captions. The Arrow columns are the MVC keys:

| type | key |
|---|---|
| short | `original_internvid` |
| short | `tarsier_activity` |
| short | `tarsier_summary` |
| short | `qwen3vl_activity` |
| long | `denoised_detailed_tarsier` |
| long | `denoised_detailed_qwen` |
| long | `pos1` |
| long | `pos2` |

LongViCLIP and ViFCLIP draw one short and one long caption at random for each video; ViFCLIP also builds its subcaptions
from the long captions.

## Evaluation

UVRB data is described in [`evaluation/EVAL.md`](evaluation/EVAL.md).
