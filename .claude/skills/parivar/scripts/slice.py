"""Cut tall full-page screenshots into readable slices for review.

    python slice.py <shots-dir> [glob=*.png] [--rail 256] [--step 1500]

Writes c-<name>-<n>.png beside each source. --rail crops the open sidebar off desktop shots
(use 0 for phone and tablet shots, where the walker closes the rail).
"""
import argparse
import glob
import os

from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("pattern", nargs="?", default="*.png")
ap.add_argument("--rail", type=int, default=256)
ap.add_argument("--step", type=int, default=1500)
a = ap.parse_args()
for f in sorted(glob.glob(os.path.join(a.dir, a.pattern))):
    base = os.path.basename(f)
    if base.startswith("c-"):
        continue
    im = Image.open(f)
    w, h = im.size
    left = a.rail if w > 1000 else 0
    im = im.crop((left, 0, w, h))
    for n, y in enumerate(range(0, h, a.step)):
        im.crop((0, y, im.size[0], min(h, y + a.step))).save(os.path.join(a.dir, f"c-{base[:-4]}-{n}.png"))
    print(base, h)
