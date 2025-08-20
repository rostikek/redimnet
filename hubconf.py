import os
import sys
import torch
from urllib.error import URLError

sys.path.append(os.path.dirname(__file__))
from redimnet.model import ReDimNetWrap

dependencies = ['torch']

# HF repo
HF_REPO = os.getenv('REDIMNET_HF_REPO', 'voice-is-cool/ReDimNet')
HF_REVISION = os.getenv('REDIMNET_REVISION', 'main')

# fallback on GitHub Releases
GH_REPO = os.getenv('REDIMNET_GH_REPO', 'IDRnD/ReDimNet')
GH_TAG = os.getenv('REDIMNET_GH_TAG', 'latest')

def _hf_url(filename: str, revision: str = HF_REVISION) -> str:
    return f"https://huggingface.co/{HF_REPO}/resolve/{revision}/{filename}"

def _gh_url(filename: str, tag: str = GH_TAG) -> str:
    return f"https://github.com/{GH_REPO}/releases/download/{tag}/{filename}"

def _build_filename(model_name: str, dataset: str, train_type: str) -> str:
    return f"{model_name}-{dataset}-{train_type}.pt"

def load_custom(model_name='b0', train_type='ptn', dataset='vox2',
                map_location=None, strict=True, revision=None, use_fallback=True):
    """
    Load ReDimNet from Hugging Face

    Args:
        model_name: 'b0' | 'b1' | 'b2' | 'b3' | 'b4' | 'b5' | 'b6' | 'S' | 'M'
        train_type: 'ptn' | 'ft_lm' | 'ft_mix'
        dataset: 'vox2' | 'vb2' | 'vb2+vox2+cnc' ...
        revision: branch/tag HF (by default HF_REVISION)
        use_fallback: try GitHub Releases, if HF unavailable
    """
    filename = _build_filename(model_name, dataset, train_type)
    urls = [_hf_url(filename, revision or HF_REVISION)]
    if use_fallback:
        urls.append(_gh_url(filename, GH_TAG))

    last_err = None
    ckpt = None
    for url in urls:
        try:
            ckpt = torch.hub.load_state_dict_from_url(
                url,
                progress=True,
                map_location=map_location,
                file_name=filename,
            )
            break
        except (URLError, RuntimeError, OSError) as e:
            last_err = e
            continue
    if ckpt is None:
        raise RuntimeError(f"Failed to download checkpoint {filename} from: {urls}. Last error: {last_err}")

    model_config = ckpt['model_config']
    state_dict   = ckpt['state_dict']

    model = ReDimNetWrap(**model_config)
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if missing or unexpected:
        print(f"[ReDimNet] load_state_dict: missing={missing}, unexpected={unexpected}")
    model.eval()
    return model

def ReDimNet(model_name='b0', train_type='ptn', dataset='vox2', **kwargs):
    """TorchHub entry point"""
    return load_custom(model_name, train_type=train_type, dataset=dataset, **kwargs)
