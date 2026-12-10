"""Load registered MTEB encoders without replacing their encoding methods."""

from mteb.types import OutputDType

from mteb.models import Video2ImagesWrapper


def load_registered(meta, model_dir, model_name, device, *, pool_video_frames=False):
    source = meta.model_copy(update={"name": str(model_dir)}) if model_dir is not None else meta
    encoder = source.load_model(device=device)
    encoder.mteb_model_meta = encoder.mteb_model_meta.model_copy(update={"name": model_name})
    if pool_video_frames:
        encoder = Video2ImagesWrapper(encoder, num_frames=8)
        # The shared precision policy needs the underlying nn.Module, rather
        # than the image encoder object held by Video2ImagesWrapper.model.
        encoder.backbone = encoder.model.model
    encoder.model_revision = meta.revision
    encoder.frame_sampling = (
        f"MTEB {type(encoder).__name__}(num_frames={encoder.num_frames}, "
        f"fps={encoder.fps}, max_frames={encoder.max_frames})"
    )
    encoder.mteb_model_meta = encoder.mteb_model_meta.model_copy(update={
        "output_dtypes": OutputDType.FLOAT32,
    })
    return encoder
