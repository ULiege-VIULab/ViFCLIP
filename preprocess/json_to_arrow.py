"""Convert the MVC captions (JSON from Hugging Face) into the Arrow file read by `dataset/pyarrow_dataset.py`.

    python preprocess/json_to_arrow.py                       # default paths under $VL_DATASET_STORE/InternVid
    python preprocess/json_to_arrow.py --src MVC.json --out MVC.arrow --videos /path/to/clips

The MVC keys are kept as the Arrow column names. With a clips folder (`--videos`, default
`$VL_DATASET_STORE/InternVid/videos` when it exists) only the videos present in it are kept, so the annotation always
matches the clips you downloaded; `--no-clip-check` keeps every record.
"""
import argparse
import json
import os
import sys
import time

import pyarrow as pa

COLUMNS = [  # MVC keys, kept as the Arrow column names
    "video",
    "original_internvid",
    "tarsier_activity",
    "tarsier_summary",
    "qwen3vl_activity",
    "denoised_detailed_tarsier",
    "denoised_detailed_qwen",
    "pos1",
    "pos2",
]
SCHEMA = pa.schema([pa.field(c, pa.string()) for c in COLUMNS])
BATCH = 100_000


def records(path):
    """MVC is a JSON array with one record per line: `[`, `{...},`, ..., `{...}`, `]`."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip().rstrip(",")
            if line not in ("", "[", "]"):
                yield json.loads(line)


def main():
    store = os.environ.get("VL_DATASET_STORE", os.path.join(os.environ.get("VL_DATA_DIR", "data"), "datasets"))
    mvc = os.path.join(store, "InternVid", "MVC", "data", "internvid_10m_flt_all_captions")
    videos = os.path.join(store, "InternVid", "videos")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=mvc + ".json", help="MVC json")
    p.add_argument("--out", default=mvc + ".arrow", help="output Arrow file")
    p.add_argument("--videos", default=videos if os.path.isdir(videos) else None, help="clips folder")
    p.add_argument("--no-clip-check", action="store_true", help="keep records whose clip is missing")
    args = p.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"refusing to overwrite {args.out}")

    present = None if args.no_clip_check or not args.videos else set(os.listdir(args.videos))
    if present is not None:
        print(f"{len(present):,} clips in {args.videos}", flush=True)

    tmp, rows, seen, t0, buf = args.out + ".partial", 0, 0, time.time(), {c: [] for c in COLUMNS}
    with pa.OSFile(tmp, "wb") as sink, pa.ipc.new_file(sink, SCHEMA) as writer:
        def flush():
            writer.write_batch(pa.RecordBatch.from_arrays([pa.array(buf[c], pa.string()) for c in SCHEMA.names], schema=SCHEMA))
            for v in buf.values():
                v.clear()

        for rec in records(args.src):
            seen += 1
            unknown = set(rec) - set(COLUMNS)
            if unknown:
                sys.exit(f"unexpected keys {sorted(unknown)} in record {seen}")
            if present is not None and rec["video"] not in present:
                continue
            for c in COLUMNS:
                buf[c].append(rec.get(c))
            rows += 1
            if rows % BATCH == 0:
                flush()
            if seen % 1_000_000 == 0:
                print(f"{seen:,} read, {rows:,} kept ({time.time() - t0:.0f}s)", flush=True)
        if buf["video"]:
            flush()
    if rows == 0:
        os.remove(tmp)
        sys.exit("no record matches a clip: the `video` names must equal the clip file names (e.g. <ytid>_<start>_<end>.mp4)")
    os.replace(tmp, args.out)
    print(f"{args.out}: {rows:,} rows kept of {seen:,} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
