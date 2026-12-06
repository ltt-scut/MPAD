import os

import torch
from torch.hub import download_url_to_file

from dinov1 import vision_transformer
from dinov2.models import vision_transformer as vision_transformer_dinov2


ENCODERS = ("dinov2reg_vit_small_14", "dinov2reg_vit_base_14")
_WEIGHTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backbones", "weights"
)


def load(name):
    if name not in ENCODERS:
        raise ValueError(f"Unsupported MPAD encoder: {name}")

    arch, patchsize = name.split("_")[-2], name.split("_")[-1]
    # Preserve the random initialization sequence of the original training runs.
    model = vision_transformer.__dict__[f'vit_{arch}'](patch_size=int(patchsize))
    model = vision_transformer_dinov2.__dict__[f'vit_{arch}'](patch_size=int(patchsize), img_size=518,
                                                           block_chunks=0, init_values=1e-8,
                                                           num_register_tokens=4,
                                                           interpolate_antialias=False,
                                                           interpolate_offset=0.1)

    if arch == "base":
        ckpt_pth = download_cached_file(
            f"https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb{patchsize}/dinov2_vitb{patchsize}_reg4_pretrain.pth")
    else:
        ckpt_pth = download_cached_file(
            f"https://dl.fbaipublicfiles.com/dinov2/dinov2_vits{patchsize}/dinov2_vits{patchsize}_reg4_pretrain.pth")

    state_dict = torch.load(ckpt_pth, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model


def download_cached_file(url):
    filename = os.path.basename(url)
    cached_file = os.path.join(_WEIGHTS_DIR, filename)
    if not os.path.exists(cached_file):
        os.makedirs(_WEIGHTS_DIR, exist_ok=True)
        download_url_to_file(url, cached_file)
    return cached_file
