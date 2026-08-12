from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image, ImageOps
import torch

from .base import Substrate

#reference: https://github.com/jsrdcht/StegaStamp-pytorch/tree/main

class StegaStampSubstrate(Substrate):
    HEIGHT = 400
    WIDTH = 400
    SECRET_SIZE = 100

    def __init__(self, ckpt_path: str, n_bits: int = 100,
                 device: str | None = None, repo_path: str | None = None):
        if n_bits > self.SECRET_SIZE:
            raise ValueError(
                f"n_bits={n_bits} exceeds StegaStamp's fixed "
                f"{self.SECRET_SIZE}-bit channel; capacity cannot be raised "
                f"without retraining."
            )
        self.n_bits = int(n_bits)
        if repo_path is not None and repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        from stegastamp.models import (
            StegaStampEncoder,
            StegaStampDecoder,
            prepare_deployment_hiding,
        )
        self._hide = prepare_deployment_hiding

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.height, self.width = self.HEIGHT, self.WIDTH
        size = os.path.getsize(ckpt_path)
        if size < 1_000_000:
            raise RuntimeError(
                f"{ckpt_path} is only {size} bytes -- almost certainly an "
                f"unfetched Git LFS pointer. Run `git lfs install && git lfs "
                f"pull` in the StegaStamp-pytorch clone before loading."
            )

        self.encoder = StegaStampEncoder(
            height=self.height, width=self.width, secret_size=self.SECRET_SIZE
        ).to(self.device)
        self.decoder = StegaStampDecoder(
            secret_size=self.SECRET_SIZE, height=self.height, width=self.width
        ).to(self.device)

        ckpt = torch.load(ckpt_path, map_location="cpu")
        try:
            self.encoder.load_state_dict(ckpt["encoder"])
            self.decoder.load_state_dict(ckpt["decoder"])
        except (KeyError, RuntimeError) as err:
            raise RuntimeError(
                f"Checkpoint did not match the assumed StegaStamp geometry "
                f"({self.height}x{self.width}, {self.SECRET_SIZE}-bit). "
                f"Underlying error: {err}"
            )

        self.encoder.eval()
        self.decoder.eval()


    def encode(self, image: np.ndarray, bits: np.ndarray) -> np.ndarray:
        bits = np.asarray(bits, dtype=np.uint8).ravel()
        assert bits.size == self.n_bits, \
            f"expected {self.n_bits} bits, got {bits.size}"
        secret = self._to_secret(bits)
        x = self._to_tensor(image)
        with torch.no_grad():
            encoded, _residual = self._hide(self.encoder, secret, x)
        return self._to_uint8(encoded)

    def decode(self, image: np.ndarray) -> np.ndarray:
        x = self._to_tensor(image)
        with torch.no_grad():
            logits = self.decoder(x)  # blind
            bits = torch.round(torch.sigmoid(logits))
        full = bits.squeeze(0).cpu().numpy().astype(np.uint8)
        return full[: self.n_bits]

    def _to_secret(self, bits: np.ndarray) -> torch.Tensor:
        padded = np.zeros(self.SECRET_SIZE, dtype=np.float32)
        padded[: bits.size] = bits
        return torch.from_numpy(padded).unsqueeze(0).to(self.device)

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        pil = ImageOps.fit(Image.fromarray(image).convert("RGB"),
                           (self.width, self.height))
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _to_uint8(self, tensor: torch.Tensor) -> np.ndarray:
        arr = tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        return (arr * 255.0).round().astype(np.uint8)

    def roundtrip_check(self, image: np.ndarray, seed: int = 0) -> float:

        rng = np.random.default_rng(seed)
        bits = rng.integers(0, 2, size=self.n_bits, dtype=np.uint8)
        recovered = self.decode(self.encode(image, bits))
        return float((recovered == bits).mean())