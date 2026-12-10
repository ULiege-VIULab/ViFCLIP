# UMT vision backbone

`vit.py` is copied unchanged from OpenGVLab/unmasked_teacher, commit
`4fb4049f5a87919882e68ccc427615ae7dab1c33`, at
`multi_modality/models/backbones/vit/vit.py`.

Source: https://github.com/OpenGVLab/unmasked_teacher/blob/4fb4049f5a87919882e68ccc427615ae7dab1c33/multi_modality/models/backbones/vit/vit.py

The upstream MIT license is included as `LICENSE`. The wrapper constructs the
backbone directly, without training-only teachers, initialization checkpoints,
or alignment decoders. Unmasked test-time features use the unchanged forward.
