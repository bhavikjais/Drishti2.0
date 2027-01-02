"""The program that holds the Cosmos model. Run by scene_ai, never imported
by the server.

It runs in Cosmos's own Python environment (.venv-cosmos), so it may use only
the standard library, Pillow and mlx_vlm. Being a separate process is the
point: running out of GPU memory kills this program, not the cameras.

    python scene_worker.py MODEL_FOLDER [cpu|gpu]

One JSON object per line. In:  {"id", "prompt", "image" (base64 JPEG), "max_tokens"}
Out: {"ready": true} once, then {"id", "text", "memory_gb"} or {"id", "error"}.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import sys

# The model is already on disk; nothing here may reach for the network.
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false")


def clean(text: str, cut_short: bool) -> str:
    """The answer without the model's private reasoning or a half sentence."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.DOTALL)
    text = re.sub(r"</?answer>", "", text)
    text = " ".join(text.split())
    if cut_short and text and text[-1] not in ".!?":
        end = max(text.rfind(mark) for mark in (". ", "! ", "? "))
        text = text[:end + 1] if end > 0 else text + "..."
    return text


def main() -> None:
    # Libraries print progress to stdout. Keep the real one for answers only.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    try:
        os.nice(10)  # the cameras come first
    except (AttributeError, OSError):
        pass

    def say(message: dict) -> None:
        out.write(json.dumps(message) + "\n")
        out.flush()

    folder = sys.argv[1]
    if sys.argv[2:] == ["cpu"]:
        import mlx.core as mx
        mx.set_default_device(mx.cpu)
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from PIL import Image

    model, processor = load(folder)
    say({"ready": True})
    for line in sys.stdin:
        job = json.loads(line)
        try:
            image = Image.open(io.BytesIO(base64.b64decode(job["image"]))).convert("RGB")
            prompt = apply_chat_template(processor, model.config, job["prompt"], num_images=1)
            result = generate(model, processor, prompt, image=[image], max_tokens=job["max_tokens"],
                              temperature=0.0, verbose=False)
            say({"id": job["id"], "text": clean(result.text, getattr(result, "finish_reason", None) == "length"),
                 "memory_gb": round(getattr(result, "peak_memory", 0.0), 2)})
        except Exception as exc:  # one bad picture must not end the program
            say({"id": job["id"], "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
