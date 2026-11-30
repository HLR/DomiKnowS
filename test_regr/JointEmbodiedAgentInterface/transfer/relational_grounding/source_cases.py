"""Render controlled source-only scenes with counterfactual spatial requests."""
import argparse
from collections import Counter
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont

from ..protocol import digest, freeze, read, sha
from .head import RELATIONS, Request

_COLORS = {"blue": (62, 117, 181), "red": (181, 62, 81), "yellow": (231, 183, 72),
           "green": (63, 145, 98), "purple": (151, 99, 169), "teal": (50, 147, 154)}
_PALETTE = tuple(_COLORS)
_MULTIPLICITY = {"train": 24, "validation": 12}
_SIZE = 384


def _light(rgb, scale):
    return tuple(min(255, round(v * scale)) for v in rgb)


def _rim(draw, x, y, width, depth, height, rgb, *, round_shape, inside=False):
    """Draw the footprint and visible side of a solid support or open container."""
    top = (x - width, y - depth, x + width, y + depth)
    bottom = (top[0], top[1] + height, top[2], top[3] + height)
    primitive = draw.ellipse if round_shape else draw.rectangle
    primitive(bottom, fill=_light(rgb, .71), outline=_light(rgb, .52), width=2)
    if round_shape:
        draw.rectangle((top[0], y, top[2], y + height), fill=_light(rgb, .77))
    primitive(top, fill=_light(rgb, 1.13), outline=_light(rgb, .55), width=2)
    if inside:
        inner = (top[0] + 5, top[1] + 4, top[2] - 5, top[3] - 4)
        primitive(inner, fill=_light(rgb, .74), outline=_light(rgb, .90), width=2)


def render(raw_path, relation, seed, *, unknown=False):
    """Return two views of one known composition and its counterfactual labels.

    This is image-space supervision. Support is expressed by visibly aligned
    contact and the container interior by its front rim. No target-domain
    geometry or object identities are used to make the scenes.
    """
    rng = random.Random(seed)
    with Image.open(raw_path) as raw:
        background = raw.convert("RGB").resize((_SIZE, _SIZE))
    base = Image.blend(Image.new("RGB", (_SIZE, _SIZE), (158, 145, 128)), background, .08)
    draw = ImageDraw.Draw(base)
    draw.polygon(((10, 118), (374, 118), (383, 370), (0, 370)), fill=(188, 171, 145))
    base_y = rng.randint(180, 245)
    color_left, color_right, candidate_color = rng.sample(_PALETTE, 3)
    anchor = "tray" if relation == "in" else rng.choice(("platform", "block"))
    candidate = rng.choice(("cylinder", "cube"))
    width = rng.randint(20, 28)
    depth = rng.randint(9, 14)
    height = rng.randint(15, 24)
    left, right = rng.randint(93, 125), rng.randint(256, 290)
    if relation in {"left of", "right of"}:
        supports = [(192, base_y, color_left)]
        candidates = [(left, base_y), (right, base_y)]
        description = [(relation, color_left, int(relation == "right of")),
                       ("left of" if relation == "right of" else "right of", color_left,
                        int(relation == "left of"))]
        if unknown:
            candidates = [(left, base_y), (left - 39, base_y + 9)] if relation == "left of" else [
                (right, base_y), (right + 39, base_y + 9)
            ]
            description = [(relation, color_left, 2)]
    else:
        supports = [(left, base_y, color_left), (right, base_y, color_left if unknown else color_right)]
        if relation == "on":
            candidates = [(x, base_y - 6) for x, _, _ in supports]
        elif relation == "in":
            candidates = [(x, base_y + 2) for x, _, _ in supports]
        elif relation == "next to":
            candidates = [(left + width + 18, base_y - 5), (right - width - 18, base_y + 6)]
        else:
            raise ValueError("unsupported rendered relation")
        description = [(relation, color_left, 2)] if unknown else [
            (relation, color_left, 0), (relation, color_right, 1)
        ]
    for x, y, color in supports:
        _rim(draw, x, y, width, depth, height, _COLORS[color],
             round_shape=anchor == "platform", inside=relation == "in")
    for x, y in candidates:
        _rim(draw, x, y - height, 10, 6, height, _COLORS[candidate_color],
             round_shape=candidate == "cylinder")
    if relation == "in":
        for x, y, color in supports:
            draw.line((x - width, y + depth, x + width, y + depth),
                      fill=_light(_COLORS[color], .95), width=3)
    numbered = base.copy()
    marker = ImageDraw.Draw(numbered)
    font = ImageFont.load_default()
    ids = rng.sample(range(8), 2)
    for (x, y), pointer in zip(candidates, ids):
        y -= height + 24
        marker.rectangle((x - 8, y - 4, x + 8, y + 11), fill="white", outline="black")
        marker.text((x - 3, y - 1), str(pointer), fill="black", font=font)
    queries = [(Request(f"{candidate_color} {candidate}", label, f"{color} {anchor}"), target)
               for label, color, target in description]
    if rng.randrange(2):
        ids.reverse()
        queries = [(query, 1 - target if target < 2 else target) for query, target in queries]
    return base, numbered, ids, queries


def prepare(config, output):
    path = config["source_observations"]
    manifest = read(path)
    if not manifest["complete"] or manifest["test_used"] or manifest["references_read"]:
        raise ValueError("require the frozen train/validation-only source observations")
    identity = read(config["split_manifest"])["splits"]
    if not set(identity["train"]).isdisjoint(identity["validation"]):
        raise ValueError("source splits overlap")
    result = []
    for split, count in _MULTIPLICITY.items():
        allowed = set(identity[split])
        entries = sorted((row for row in manifest["episodes"] if row["split"] == split),
                         key=lambda row: digest([42, "relation-background", row["episode_id"]]))
        if {row["episode_id"] for row in entries} != allowed:
            raise ValueError(f"source observation split differs for {split}")
        mix = [relation for relation in RELATIONS for _ in range(count)]
        for index, (relation, row) in enumerate(zip(mix, entries)):
            image = row["raw_image"]
            image_sha = sha(image)
            if image_sha != row["files"][image]:
                raise ValueError("source image changed")
            folder = output / split / f"case{index:03}"
            folder.mkdir(parents=True, exist_ok=False)
            base, tagged, ids, queries = render(image, relation, 42 + index + (10000 if split == "validation" else 0),
                                               unknown=index % 6 == 0)
            originals = [folder / f"{name}.png" for name in ("rgb", "numbered")]
            for path, picture in zip(originals, (base, tagged)):
                picture.save(path)
            for query_index, (query, target) in enumerate(queries):
                result.append({"episode_id": f"{split}/{index:03}/{query_index}", "split": split,
                               "source_episode": row["episode_id"], "background_sha256": image_sha,
                               "images": list(map(str, originals)), "files": {str(p): sha(p) for p in originals},
                               "candidate_ids": ids, "query": vars(query), "target": target})
    for field in ("source_episode", "background_sha256"):
        train = {r[field] for r in result if r["split"] == "train"}
        valid = {r[field] for r in result if r["split"] == "validation"}
        if train & valid:
            raise ValueError(f"rendered source split overlaps on {field}")
    freeze(output / "manifest.json", {"source_observations_sha256": sha(config["source_observations"]),
                                     "source_split_sha256": sha(config["split_manifest"]),
                                     "source_kind": "procedural spatial scenes over VLABench RGB backgrounds",
                                     "cases": result, "counts": dict(Counter(r["split"] for r in result))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(read(args.config), args.output)


if __name__ == "__main__":
    main()
