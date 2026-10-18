from dataclasses import dataclass

import numpy as np

from .ecc import crc, scrambler
from .ecc.polar import PolarCode
from .payload.schema import LAYOUT_V1, layout_bits, pack, unpack
from .payload.version import CURRENT_VERSION as PAYLOAD_VERSION

N_CHANNEL = 256                
SCALING_W = 0.4               
LIST_SIZE = 8

_CODE = PolarCode(layout_bits(LAYOUT_V1), N=N_CHANNEL, list_size=LIST_SIZE,
                  crc_poly=crc.CRC24C_5G)


@dataclass
class Extraction:
    ok: bool                   
    fields: dict | None      
    reason: str               


def fields_to_bits(fields: dict) -> np.ndarray:
    """Integer fields -> the 256 bits PixelSeal should embed."""
    fields = {**fields, "version": PAYLOAD_VERSION}
    return scrambler.scramble(_CODE.encode(pack(fields, LAYOUT_V1)))


def logits_to_fields(logits: np.ndarray) -> Extraction:
    """PixelSeal's 256 raw logits -> decoded fields, or a flagged failure."""
    payload, passed = _CODE.decode(scrambler.descramble_logits(logits), soft=True)
    if not passed:
        return Extraction(False, None, "crc_fail")
    fields = unpack(payload, LAYOUT_V1)
    if fields["version"] != PAYLOAD_VERSION:
        return Extraction(False, None, "unknown_version")
    return Extraction(True, fields, "ok")

def make_substrate(repo_path: str, **kwargs):
    from .adapters.pixelseal import PixelSealSubstrate
    return PixelSealSubstrate(n_bits=N_CHANNEL, repo_path=repo_path,
                              scaling_w=SCALING_W, **kwargs)


def embed(image: np.ndarray, fields: dict, substrate) -> np.ndarray:
    return substrate.encode(image, fields_to_bits(fields))


def extract(image: np.ndarray, substrate) -> Extraction:
    return logits_to_fields(substrate.decode_soft(image))