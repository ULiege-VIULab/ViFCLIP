# Bundled checkpoint backbones

Copied from this repository's `models/backbones/clip/` and `models/pe_stretch.py`.
The BPE vocabulary is included beside the tokenizer.

Imports now resolve within this package. Model structure, parameter names and
forward computations are preserved, including the frame-to-register attention
switch. `ViFCLIP` disables that switch for inference; register tokens remain active.
LongViCLIP uses the same backbones. Neither wrapper needs the training repository
or `model_hf/`.
