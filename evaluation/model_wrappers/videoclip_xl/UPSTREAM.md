# Upstream source and model assets

This adapter uses Alibaba PAI's [VideoCLIP-XL Hugging Face repository](https://huggingface.co/alibaba-pai/VideoCLIP-XL), pinned to commit `1622f6bb5ae49dabec829091833121f1dfeef24a`.

The Python files under `upstream/` are adapted copies of the repository's `modeling.py` and `utils/{text_encoder,vision_encoder}/` source files. The adapter downloads `VideoCLIP-XL.bin` and `utils/text_encoder/bpe_simple_vocab_16e6.txt.gz` from that same revision. The checkpoint SHA-256 is `413b6adfd78dd4c0e602df1b5aaa21f3ff35d8f00993069fd51f0c924e0a0113`.

The Hugging Face model card declares the repository license as CC-BY-NC-SA-4.0. See the upstream repository for its complete license terms and attribution.
