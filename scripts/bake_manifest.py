"""Build-time script: bake selected models into the image from a host cache.

Invoked from the Dockerfile with the host cache bind-mounted. Copies the
requested model dirs into the image, pulls metadata from the shipped registry,
and writes a `baked.json` manifest consumed by `splifft.server`.

Fails loudly if any requested model is missing required files.
"""

from __future__ import annotations

import argparse
import importlib.resources
import json
import shutil
import sys
from pathlib import Path

METADATA_FIELDS = (
    "authors",
    "purpose",
    "architecture",
    "output",
    "description",
    "created_at",
    "model_size",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", required=True, help="comma-separated model ids to bake")
    parser.add_argument("--src", required=True, type=Path, help="host cache root")
    parser.add_argument("--dst", required=True, type=Path, help="image destination for model dirs")
    parser.add_argument("--manifest", required=True, type=Path, help="output manifest path")
    args = parser.parse_args()

    ids = [i.strip() for i in args.ids.split(",") if i.strip()]
    if not ids:
        print("error: --ids is empty", file=sys.stderr)
        return 2

    registry_res = importlib.resources.files("splifft").joinpath("data", "registry.json")
    registry: dict[str, dict] = json.loads(registry_res.read_text())

    args.dst.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict] = {}

    for mid in ids:
        src_dir = args.src / mid
        src_config = src_dir / "config.json"
        src_ckpt = src_dir / "model.ckpt"
        if not src_config.exists():
            print(f"error: {src_config} not found for model {mid!r}", file=sys.stderr)
            return 2
        if not src_ckpt.exists():
            print(f"error: {src_ckpt} not found for model {mid!r}", file=sys.stderr)
            return 2

        dst_dir = args.dst / mid
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_config = dst_dir / "config.json"
        dst_ckpt = dst_dir / "model.ckpt"
        shutil.copy2(src_config, dst_config)
        shutil.copy2(src_ckpt, dst_ckpt)

        reg_entry = registry.get(mid, {})
        if not reg_entry:
            print(f"warning: {mid!r} not present in shipped registry; metadata will be empty",
                  file=sys.stderr)
        metadata = {k: reg_entry[k] for k in METADATA_FIELDS if k in reg_entry}

        entries[mid] = {
            "config_path": str(dst_config),
            "checkpoint_path": str(dst_ckpt),
            "metadata": metadata,
        }
        size_mb = dst_ckpt.stat().st_size / 1_000_000
        print(f"baked {mid} -> {dst_dir} ({size_mb:.1f} MB)")

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps({"models": entries}, indent=2))
    print(f"wrote manifest to {args.manifest} ({len(entries)} models)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
