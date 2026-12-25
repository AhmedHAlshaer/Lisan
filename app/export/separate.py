"""Estimate a stereo background with the local voice-separation pilot model."""

import numpy as np

# background() subtracts this multiple of the model's vocal estimate; stems divide it back out.
VOCAL_SCALE = 1.021


def background(original, model):
    import onnxruntime
    import torch
    from scipy.signal import resample_poly

    # The pilot model uses 44.1 kHz stereo with an MDX spectrogram input.
    stereo = resample_poly(original.T, 147, 160, axis=1).astype(np.float32)
    fft, hop, bins, frames = 7680, 1024, 3072, 256
    chunk = (frames - 1) * hop
    overlap = fft // 2
    stride = chunk - 2 * overlap
    window = torch.hann_window(fft)
    fade = np.ones(chunk, dtype=np.float32)
    fade[:overlap] = np.linspace(0, 1, overlap)
    fade[-overlap:] = np.linspace(1, 0, overlap)
    prepared = np.pad(stereo, ((0, 0), (overlap, chunk)))
    weights = np.zeros(prepared.shape[1], dtype=np.float32)
    vocals = np.zeros_like(prepared)

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    input_layer = session.get_inputs()[0]
    if len(input_layer.shape) != 4 or input_layer.shape[1:] != [4, bins, frames]:
        raise ValueError("Unexpected voice separator input shape.")
    for start in range(0, stereo.shape[1], stride):
        span = slice(start, start + chunk)
        signal = torch.from_numpy(prepared[:, span])
        spectrum = torch.stft(signal, fft, hop, window=window, center=True, return_complex=True)
        source = torch.view_as_real(spectrum[:, :bins]).permute(0, 3, 1, 2)
        source = source.reshape(1, 4, bins, frames).contiguous()
        source[:, :, :3, :] = 0
        estimate = session.run(None, {input_layer.name: source.numpy()})[0]
        estimate = torch.from_numpy(estimate).reshape(2, 2, bins, frames).permute(0, 2, 3, 1)
        spectrum = torch.view_as_complex(estimate.contiguous())
        padded = torch.nn.functional.pad(spectrum, (0, 0, 0, fft // 2 + 1 - bins))
        restored = torch.istft(padded, fft, hop, window=window, center=True, length=chunk).numpy()
        vocals[:, span] += restored * fade
        weights[span] += fade

    valid = slice(overlap, overlap + stereo.shape[1])
    speech = vocals[:, valid] / np.maximum(1e-5, weights[valid])
    estimate = resample_poly(speech, 160, 147, axis=1).T[:len(original)]
    return original - VOCAL_SCALE * estimate
