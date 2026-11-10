"""Build held-out external datasets whose adapters live in this repo (ext_adapters/), with ACE's own window
builder and checker (read-only import from /data/asoc; nothing in ACE changes).

    python ext_build.py build guide        # -> /data/ext_datasets/guide, then the same checks as ACE's
    python ext_build.py check guide

Config: configs/ext_datasets_hermes.yaml (same shape as ACE's configs/ext_datasets.yaml). Each adapter is
registered under ACE's adapter namespace at runtime so `ext_windows.build` can import it. Run with ACE's venv:
/data/asoc/venv/bin/python -I ext_build.py ...  (it adds /data/asoc and this folder to sys.path itself).
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ACE = Path("/data/asoc")
for p in (str(ACE), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import yaml  # noqa: E402

from asoc.preprocess import ext_windows as core  # noqa: E402

CONFIG = HERE / "configs" / "ext_datasets_hermes.yaml"


def register(cfg: dict) -> None:
    for d in cfg["datasets"].values():
        name = d["adapter"]
        sys.modules[f"asoc.ext.adapters.{name}"] = importlib.import_module(f"ext_adapters.{name}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("build", "check"))
    ap.add_argument("dataset")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(CONFIG.read_text())
    register(cfg)
    if a.cmd == "build":
        res = core.build(a.dataset, cfg=cfg)
        print(f"{a.dataset}: {len(res['stats'])} windows -> {res['root']}; skipped {len(res['skipped'])}")
    problems = core.check(a.dataset)
    for p in problems:
        print("PROBLEM", p)
    print(f"check: {'PASS' if not problems else f'{len(problems)} problems'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
