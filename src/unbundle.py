"""Split a browser-downloaded raw bundle into the per-chunk files that
src.download would have written. The content is unchanged.

    python -m src.unbundle path/to/pm25_openmeteo_raw_bundle.json [more bundles...]
"""
import json
import sys
from pathlib import Path

from src import config


def unbundle(path):
    bundle = json.loads(Path(path).read_text())
    for name, content in bundle.items():
        (config.RAW_DIR / name).write_text(json.dumps(content))
        print("wrote", name)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        unbundle(p)
