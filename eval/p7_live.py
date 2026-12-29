"""一轮授权对应一次性目录。默认离线，使用 P6 同三张主体及相同画像。"""

import argparse
from unittest.mock import patch

from app.application.retrieval import feed

from .p6_live import validate
from .suite import RUNS

PINNED = {
    "B001": (
        "a927374b21f894511a8eee91a3d8a602c438dabe622af693de07fea8d044d0e4",
        "0558516ee370ee40f3359f02ac3bca9ac749dab79fbb5514874c851c289c0198",
    ),
    "B010": (
        "193abec542659be5071ff8901a360580828a63a3a57ed217bf071e4a5b2d26f1",
        "9218ab63af27452ac39478a3a3a797e36b5a61cf58ba7f02b28578582b488674",
    ),
    "B013": (
        "390d446e4b5d2976683e8ade2aab67d5f6f542ea11a0c17a61c5ccc97b291842",
        "458269e0babd3e73763d8f707b17f9bd70c7d72d107d18723567adfe8a93506e",
    ),
}

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--authorized-live", action="store_true", help="须单独授权上传缩略图、候选文字及计费"
    )
    cli.add_argument(
        "--recheck", choices=PINNED, help="单款复测。首发前独占样本，独立保存首次实测。"
    )
    args = cli.parse_args()
    with patch.object(feed, "LIVE", feed.SEED):
        validate(
            args.authorized_live,
            dest=RUNS / ("p7-recheck" if args.recheck else "p7-live"),
            pinned=PINNED,
            sample=args.recheck,
        )
