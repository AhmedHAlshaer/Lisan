"""Embed a voice with CAM++ from the local Seed-VC checkout, offline."""

import sys

# Seed-VC downloads CAM++ into its own checkpoints cache, so analysis needs no other copy.
REPO = "funasr/campplus"
WEIGHTS = "campplus_cn_common.bin"
CHECKPOINTS = "checkpoints"
# CAM++ was trained on 80-bin Kaldi filterbanks and gives 192-value voice embeddings.
MEL_BINS = 80
EMBEDDING_SIZE = 192


def load_model(seed_vc):
    """Build CAM++ from Seed-VC's source with weights already in its cache."""
    from huggingface_hub import hf_hub_download
    import torch

    weights = hf_hub_download(REPO, WEIGHTS, cache_dir=seed_vc / CHECKPOINTS, local_files_only=True)
    if str(seed_vc) not in sys.path:
        sys.path.append(str(seed_vc))
    from modules.campplus.DTDNN import CAMPPlus

    model = CAMPPlus(feat_dim=MEL_BINS, embedding_size=EMBEDDING_SIZE)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


def load_embedder(seed_vc, sample_rate):
    """Return a function from mono samples to a CAM++ voice embedding."""
    import numpy as np
    import torch
    import torchaudio

    model = load_model(seed_vc)

    def embed(samples):
        audio = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).unsqueeze(0)
        features = torchaudio.compliance.kaldi.fbank(audio, num_mel_bins=MEL_BINS, dither=0,
                                                     sample_frequency=sample_rate)
        with torch.inference_mode():
            return model((features - features.mean(0, keepdim=True)).unsqueeze(0))[0].numpy()

    return embed
