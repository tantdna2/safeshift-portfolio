"""Run optional CPU inference on a locally drawn image and a user-supplied checkpoint."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from safeshift.models.local_backend import BACKENDS, LocalVLM


def synthetic_image():
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (448, 448), "#d3d9df")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 310, 447, 447), fill="#8596a6")
    draw.rectangle((55, 95, 185, 310), fill="#435569", outline="#26374a", width=5)
    draw.rectangle((73, 133, 165, 215), fill="#e5c461", outline="#26374a", width=4)
    draw.ellipse((226, 355, 390, 388), fill="#295b91")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    model = LocalVLM(args.backend, args.checkpoint)
    with synthetic_image() as image:
        result = model.predict(image)
    print(json.dumps({"scope": "SYNTHETIC_IMAGE", **asdict(result)}, allow_nan=False))


if __name__ == "__main__":
    main()
