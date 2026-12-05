"""Render independent, geometrically labeled support-relation pairs in MuJoCo."""
import argparse
from collections import Counter
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw

from ..protocol import digest, freeze, sha


SIZE = 384
SPLITS = {"train": (80, 16), "calibration": (24, 12), "validation": (32, 16)}
COLORS = {
    "blue": (.2, .38, .66), "red": (.68, .24, .24), "ivory": (.76, .74, .63),
    "green": (.3, .53, .29), "amber": (.67, .48, .2), "purple": (.52, .32, .59),
}


def geometry(seed, swapped, ambiguous=False):
    rng = random.Random(seed)
    colors = rng.sample(list(COLORS), 3)
    shapes = rng.sample(("platform", "pedestal", "plinth"), 2)
    heights = tuple(rng.uniform(.024, .052) for _ in range(2))
    centers = [(rng.uniform(-.23, -.15), rng.uniform(-.10, .07)),
               (rng.uniform(.15, .23), rng.uniform(-.10, .07))]
    layouts = (1, 0) if swapped else (0, 1)
    objects = tuple((shapes[i], colors[i], heights[i]) for i in range(2))
    if ambiguous:
        objects = (objects[0], objects[0])
    supports = [(*center, *objects[layout]) for center, layout in zip(centers, layouts)]
    item = rng.choice(("block", "cup", "dish"))
    item_radius, item_height = rng.uniform(.034, .050), rng.uniform(.017, .033)
    item_color = rng.choice(("charcoal", "gray", colors[2]))
    angle = rng.uniform(-.30, .30)
    camera = np.array((.78 * math.sin(angle), -.78 * math.cos(angle), rng.uniform(.64, .94)))
    background = tuple(rng.uniform(.32, .72) for _ in range(3))
    # ID assignment uses an independent stream for each pair member.
    ids = random.Random(seed * 2 + int(swapped)).sample(range(4), 4)
    return {"supports": supports, "camera": camera.tolist(), "background": background,
            "item": item, "item_radius": item_radius, "item_height": item_height, "item_color": item_color,
            "anchor": objects[0][:2], "ids": ids}


def support_label(scene):
    # Both projected items are centered at their own support top. The supports
    # have disjoint footprints, so the named support uniquely determines contact.
    left, right = scene["supports"]
    if math.dist(left[:2], right[:2]) < .24 or scene["item_radius"] >= .059:
        raise ValueError("overlapping support footprints or unsupported object")
    sides = [i for i, support in enumerate(scene["supports"]) if tuple(support[2:4]) == tuple(scene["anchor"])]
    if len(sides) not in (1, 2):
        raise ValueError("invalid named support")
    return sides[0] if len(sides) == 1 else 2


def vec(values):
    return " ".join(f"{float(x):.7f}" for x in values)


def solid(name, shape, size, position, color):
    return (f'<geom name="{name}" type="{shape}" size="{vec(size)}" pos="{vec(position)}" '
            f'rgba="{vec((*color, 1))}"/>')


def scene_xml(scene):
    camera = np.array(scene["camera"])
    direction = -camera / np.linalg.norm(camera)
    right = np.cross(direction, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    background = scene["background"]
    components = [solid("table", "box", (.53, .49, .025), (0, 0, -.025), background)]
    item_palette = {**COLORS, "charcoal": (.15, .16, .18), "gray": (.56, .58, .6)}
    color = item_palette[scene["item_color"]]
    radius, height = scene["item_radius"], scene["item_height"]
    for side, (x, y, shape, hue, half_height) in enumerate(scene["supports"]):
        kind = "box" if shape != "pedestal" else "cylinder"
        size = (.066, .062, half_height) if kind == "box" else (.063, half_height)
        components.append(solid(f"support{side}", kind, size, (x, y, half_height), COLORS[hue]))
        bottom = 2 * half_height
        if scene["item"] == "block":
            components.append(solid(f"item{side}", "box", (radius, radius * .78, height / 2),
                                    (x, y, bottom + height / 2), color))
        else:
            components.append(solid(f"item{side}", "cylinder", (radius * .72, height / 3),
                                    (x, y, bottom + height / 3), color))
            # Ring segments leave a visible opening and share the item's color.
            for n in range(16):
                angle = math.tau * n / 16
                position = (x + radius * .78 * math.cos(angle), y + radius * .78 * math.sin(angle),
                            bottom + (.78 if scene["item"] == "dish" else 1.02) * height)
                components.append(solid(f"rim{side}_{n}", "ellipsoid",
                                        (radius * .23, radius * .23, height * .40), position, color))
    visual = (f'<visual><global offwidth="{SIZE}" offheight="{SIZE}"/>'
              '<headlight diffuse=".38 .38 .38" ambient=".32 .32 .32"/></visual>')
    return (f'<mujoco>{visual}<worldbody><light pos="-.4 -.3 1.2" dir=".3 .2 -1"/>'
            f'<camera name="observer" pos="{vec(camera)}" xyaxes="{vec((*right, *up))}" fovy="47"/>'
            + "".join(components) + "</worldbody></mujoco>")


def render(scene, folder):
    import mujoco

    model = mujoco.MjModel.from_xml_string(scene_xml(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=SIZE, width=SIZE)
    try:
        renderer.update_scene(data, camera="observer")
        rgb = Image.fromarray(renderer.render().copy())
        renderer.enable_segmentation_rendering()
        masks = renderer.render().copy()
    finally:
        close = getattr(renderer, "close", None)
        if close is not None:
            close()
        else:
            # The archived LIBERO runtime predates Renderer.close().
            renderer._mjr_context.free()
            renderer._gl_context.free()
    tagged = rgb.copy()
    draw = ImageDraw.Draw(tagged)
    names = []
    for n in range(2):
        names.append([f"item{n}", *[f"rim{n}_{i}" for i in range(16)]])
    names.extend([[f"support{n}"] for n in range(2)])
    for pointer, geoms in zip(scene["ids"], names, strict=True):
        indices = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, key) for key in geoms} - {-1}
        y, x = np.where(np.isin(masks[..., 0], list(indices)) &
                        (masks[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
        if len(x) < 8:
            raise ValueError("source geometry is not visible")
        cx, cy = int(np.median(x)), int(np.median(y))
        draw.rectangle((cx - 3, cy - 3, cx + 14, cy + 13), fill="white", outline="black")
        draw.text((cx, cy), str(pointer), fill="black")
    folder.mkdir(parents=True, exist_ok=False)
    paths = [folder / "raw.png", folder / "numbered.png"]
    for path, picture in zip(paths, (rgb, tagged), strict=True):
        picture.save(path)
    return list(map(str, paths)), {str(path): sha(path) for path in paths}


def prepare(output, splits=SPLITS, *, seed_stream=1):
    records = []
    for split_index, (split, (pairs, unknowns)) in enumerate(splits.items(), seed_stream):
        for n in range(pairs + unknowns):
            pair = f"{split}/{n:03d}"
            for swapped in range(2 if n < pairs else 1):
                scene = geometry(split_index * 10000 + n, swapped, ambiguous=n >= pairs)
                label = support_label(scene)
                if n < pairs and label != swapped:
                    raise ValueError("counterfactual did not flip its geometry label")
                identity = f"{pair}/{swapped}"
                images, files = render(scene, output / identity)
                anchor_shape, anchor_color = scene["anchor"]
                instruction = f"Pick the {scene['item_color']} {scene['item']} on the {anchor_color} {anchor_shape}"
                public = {"instruction": instruction, "images": images,
                          "candidate_ids": scene["ids"][:2], "entities": [f"entity_{i:03d}" for i in range(4)]}
                private = {"target": label, "geometry": scene}
                records.append({"pair": pair, "split": split, "episode_id": identity, "public": public,
                                "private": private, "files": files})
            if (n + 1) % 16 == 0:
                print(f"[support-pairs] {split} {n + 1}/{pairs + unknowns}", flush=True)
    hashes = [row["files"][row["public"]["images"][0]] for row in records]
    if len(hashes) != len(set(hashes)):
        raise ValueError("duplicate source RGB images")
    freeze(output / "manifest.json", {"format": "synthetic-mujoco-support-pairs-v1",
                                     "generator_sha256": sha(__file__), "cases": records,
                                     "counts": dict(Counter(r["split"] for r in records)),
                                     "source_fingerprint": digest(hashes)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--independent-qualification", action="store_true")
    args = p.parse_args()
    if args.independent_qualification:
        prepare(args.output.resolve(), {"qualification": (32, 16)}, seed_stream=4)
    else:
        prepare(args.output.resolve())


if __name__ == "__main__":
    main()
