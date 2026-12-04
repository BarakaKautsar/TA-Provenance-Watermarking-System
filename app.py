from __future__ import annotations

import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import gradio as gr
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from provwm import pipeline, provenance as PV
from provwm.payload import keywords as kwmod
from provwm.payload import model_id
from harness.metrics import psnr, ssim

VIDEOSEAL_DIR = os.path.abspath(os.path.expanduser(
    os.environ.get("VIDEOSEAL_DIR", "~/Documents/videoseal")))
if not os.path.isdir(VIDEOSEAL_DIR):
    sys.exit(f"videoseal not found at {VIDEOSEAL_DIR}. "
             f"Set VIDEOSEAL_DIR to your clone of facebookresearch/videoseal.")

print(f"Loading PixelSeal from {VIDEOSEAL_DIR} ...")
t0 = time.perf_counter()
SUB = pipeline.make_substrate(VIDEOSEAL_DIR)
print(f"  ready in {time.perf_counter() - t0:.1f}s  "
      f"(device={SUB.device}, scaling_w={SUB.scaling_w}, n_bits={SUB.n_bits})")

print("Loading KeyBERT ...")
t0 = time.perf_counter()
kwmod.warmup() 
print(f"  ready in {time.perf_counter() - t0:.1f}s")

PROVIDERS = list(model_id.VARIANTS)
DEFAULT_PROVIDER = "stability" if "stability" in PROVIDERS else PROVIDERS[0]


def variants_for(provider: str) -> list[str]:
    return list(model_id.VARIANTS[provider])


def default_variant(provider: str) -> str:
    vs = variants_for(provider)
    return next((v for v in vs if v != "unknown"), vs[0])


def to_rgb(image: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(image).convert("RGB"))


def parse_timestamp(text: str | None) -> datetime:
    text = (text or "").strip()
    if not text:
        return datetime.now(timezone.utc)
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
    except ValueError:
        raise gr.Error("Timestamp must be YYYY-MM-DD HH:MM (UTC), or blank for now.")


WIB = ZoneInfo("Asia/Jakarta")


def fmt_time(dt: datetime) -> str:
    return f"{dt:%Y-%m-%d %H:%M} UTC ({dt.astimezone(WIB):%H:%M} WIB)"


def fmt_keywords(words) -> str:
    return ", ".join(w if w is not None else "—" for w in words)


# PAYLOAD_NOTE = (
#     "Payload: **104 bits** = version 4 · creator hash 24 · model 10 · "
#     "timestamp 24 · keywords 42, plus **CRC-24**, polar-coded into "
#     "PixelSeal's **256-bit** channel."
# )

def do_embed(image, prompt, creator, provider, variant, ts_text):
    if image is None:
        raise gr.Error("Upload an image first.")
    if not (prompt or "").strip():
        raise gr.Error("Enter the prompt used to generate the image.")

    img = to_rgb(image)
    created_at = parse_timestamp(ts_text)

    t0 = time.perf_counter()
    try:
        wm, info = PV.embed_provenance(
            img, SUB,
            prompt=prompt.strip(),
            creator_id=(creator or "").strip() or None,
            provider=provider, variant=variant,
            created_at=created_at,
        )
    except Exception as e:
        raise gr.Error(f"Embedding failed: {e}")
    elapsed = time.perf_counter() - t0

    
    out_path = Path(tempfile.mkdtemp()) / "watermarked.png" #png lossless
    Image.fromarray(wm).save(out_path, format="PNG")

    h, w = wm.shape[:2]
    report = "\n".join([
        f"### Embedded in {elapsed:.2f} s",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Size | {w} × {h} px |",
        f"| PSNR | {psnr(img, wm):.2f} dB |",
        f"| SSIM | {ssim(img, wm):.4f} |",
        f"| Keywords | {fmt_keywords(info.encoded_keywords)} |",
        f"| Model | {provider} / {variant} |",
        f"| Timestamp | {fmt_time(created_at)} |",
        f"| Creator | {'hashed (24-bit)' if (creator or '').strip() else 'none'} |",
        "",
        "“—” = empty slot (fewer than 3 codebook words in the prompt).",
        "",
        # PAYLOAD_NOTE,
    ])
    return wm, str(out_path), report


FAIL_MESSAGES = {
    "crc_fail": (
        "### No valid provenance payload found\n"
        "Either the image carries no watermark, or it was damaged too much to recover. The CRC check rejected the decoded bits (nothing is reported rather than a possibly wrong record)."
    ),
    "unknown_version": (
        "### Unknown payload version\n"
        "The payload passed the integrity check but uses a format version this decoder does not know."
    ),
}


def do_extract(image, claimed):
    if image is None:
        raise gr.Error("Upload an image first.")

    img = to_rgb(image)
    claimed = (claimed or "").strip() or None

    t0 = time.perf_counter()
    try:
        res = PV.extract_provenance(img, SUB, claimed_creator=claimed)
    except Exception as e:
        raise gr.Error(f"Extraction failed: {e}")
    elapsed = time.perf_counter() - t0

    if not res.ok:
        msg = FAIL_MESSAGES.get(res.reason, f"### Extraction failed ({res.reason})")
        return f"{msg}\n\n_Checked in {elapsed:.2f} s._"

    r = res.record
    if claimed is None:
        creator_line = "not checked (no claimed creator given)"
    elif r.creator_match:
        creator_line = f"✅ matches “{claimed}”"
    else:
        creator_line = f"❌ does not match “{claimed}”"

    return "\n".join([
        f"### ✅ Provenance recovered in {elapsed:.2f} s",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Keywords | {fmt_keywords(r.keywords)} |",
        f"| Model | {r.provider} / {r.variant} |",
        f"| Timestamp | {fmt_time(r.created_at)} |",
        f"| Creator | {creator_line} |",
        f"| Format version | {r.version} |",
    ])

# UI
with gr.Blocks(title="Provenance Watermarking") as demo:
    gr.Markdown(
        "# Provenance Watermarking for AI-Generated Images\n"
    )

    with gr.Tab("Embed"):
        with gr.Row():
            with gr.Column():
                e_img = gr.Image(label="Image", type="numpy", image_mode="RGB",
                                 sources=["upload", "clipboard"])
                e_prompt = gr.Textbox(label="Prompt", lines=3,
                                      placeholder="The text prompt used to generate the image")
                e_creator = gr.Textbox(label="Creator ID (optional)")
                with gr.Row():
                    e_provider = gr.Dropdown(PROVIDERS, value=DEFAULT_PROVIDER,
                                             label="Provider")
                    e_variant = gr.Dropdown(variants_for(DEFAULT_PROVIDER),
                                            value=default_variant(DEFAULT_PROVIDER),
                                            label="Model")
                e_ts = gr.Textbox(label="Timestamp (UTC, optional)",
                                  placeholder="YYYY-MM-DD HH:MM — blank = now")
                e_btn = gr.Button("Embed watermark", variant="primary")
            with gr.Column():
                e_out = gr.Image(label="Watermarked image", type="numpy",
                                 format="png", interactive=False)
                e_file = gr.File(label="Download (PNG)")
                e_report = gr.Markdown()

        e_provider.change(
            lambda p: gr.Dropdown(choices=variants_for(p), value=default_variant(p)),
            inputs=e_provider, outputs=e_variant,
        )
        e_btn.click(do_embed,
                    inputs=[e_img, e_prompt, e_creator, e_provider, e_variant, e_ts],
                    outputs=[e_out, e_file, e_report])

    with gr.Tab("Extract"):
        with gr.Row():
            with gr.Column():
                x_img = gr.Image(label="Image to check", type="numpy",
                                 image_mode="RGB", sources=["upload", "clipboard"])
                x_claim = gr.Textbox(label="Claimed creator ID (optional)",
                                     placeholder="Checked against the embedded 24-bit hash")
                x_btn = gr.Button("Extract provenance", variant="primary")
            with gr.Column():
                x_report = gr.Markdown()

        x_btn.click(do_extract, inputs=[x_img, x_claim], outputs=x_report)


if __name__ == "__main__":
    demo.launch(share=os.environ.get("GRADIO_SHARE") == "1")