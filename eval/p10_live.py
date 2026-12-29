"""P10 单次校准，沿用 P9 的原始输入、模型、独占输出与调用上限。"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from . import live
from .p9_live import trial
from .suite import RUNS

ROOT = RUNS / "p10"


def main():
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--authorized-live", dest="mode", action="store_const", const="live")
    flags.add_argument("--smoke", dest="mode", action="store_const", const="smoke")
    live.LIMITS.update(chat=7, reference=8, image=1)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as directory:
        trial(Path(directory), parser.parse_args().mode or "check", destination=ROOT / "live")


if __name__ == "__main__":
    main()
