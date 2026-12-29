"""Per-launch cache for derived gallery scores. Never persist reference bytes or text."""

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from app.application.harness.trace import stage
from app.application.retrieval.design_quality import aesthetics, reject_design
from app.infrastructure.inference.client import ENV


class QualityCache:
    def __init__(self):
        self.rows = {}
        self.hits = 0
        self.count = 0
        socket = os.environ.get(ENV)
        self.path = Path(socket).with_name("quality.json") if socket else None
        if self.path:
            try:
                if self.path.stat().st_size <= 2_000_000:
                    data = json.loads(self.path.read_bytes())
                    if isinstance(data, dict):
                        self.rows = data
            except (ValueError, OSError):
                pass

    def score(self, jpeg, digest, reading, margin, style):
        self.count += 1
        key = hashlib.sha256(
            json.dumps(["quality-v1", digest, reading, margin, style]).encode()
        ).hexdigest()
        cached = self.rows.get(key)
        if (
            isinstance(cached, list)
            and len(cached) == 2
            and isinstance(cached[0], str)
            and type(cached[1]) in (int, float)
            and 0 <= cached[1] <= 1
        ):
            self.hits += 1
            return cached
        with Image.open(io.BytesIO(jpeg)) as img:
            reason = reject_design(img, reading, margin)
            if not reason and margin > 0 and style < -0.035:
                reason = "clutter"
            quality = 0.0 if reason else float(aesthetics(img, reading, margin, style))
        self.rows[key] = [reason, quality]
        return reason, quality

    def publish(self):
        if not self.path:
            return
        with stage("inference.gallery", items=self.count, hits=self.hits):
            if self.hits == self.count:
                return
            try:
                with NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
                    tmp.write(
                        json.dumps(dict(list(self.rows.items())[-12000:]), allow_nan=False).encode()
                    )
                os.replace(tmp.name, self.path)
            except (OSError, ValueError):
                pass
