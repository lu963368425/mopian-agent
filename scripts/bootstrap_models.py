"""Install a pinned model set. No model downloads take place in the request path."""

import argparse
import hashlib
import os
import shutil
import tempfile
import time
from pathlib import Path

import httpx

from app.infrastructure.config import ROOT
from app.infrastructure.embedding import clip_model, design_embedding, multichannel_weights
from app.infrastructure.vision import sam2
from scripts import install_super_resolution as sr

MODELS = ROOT / "runtime/models"
PROFILES = ("lite", "standard", "full")


class ModelNetworkError(RuntimeError):
    """Transient download failure. Never raised for corrupt or missing local files."""


def manifest(profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile}")
    if profile == "lite":
        return {}
    files = {}
    for module, folder in (
        (clip_model, "clip-b32"),
        (design_embedding, "design-bge-small-zh"),
        (sam2, "sam2.1-tiny"),
    ):
        if module is sam2 and profile != "full":
            continue
        repo = module.REPO if module is sam2 else module.MODEL
        for name, digest in module.FILES.items():
            remote = (
                "onnx/" + name
                if module is sam2 or ("/" not in name and name.endswith(".onnx"))
                else name
            )
            url = f"https://huggingface.co/{repo}/resolve/{module.REVISION}/{remote}"
            files[Path(folder) / Path(name).name] = url, digest
    if profile == "full":
        for name, spec in multichannel_weights.FILES.items():
            files[Path("multichannel") / name] = spec
        files[sr.WEIGHTS.relative_to(MODELS)] = sr.URL, sr.DIGEST
    return files


def matches(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest() == digest


def fetch(url, target):
    with httpx.stream("GET", url, follow_redirects=True, timeout=100) as response:
        response.raise_for_status()
        with target.open("wb") as out:
            for block in response.iter_bytes(1024 * 1024):
                if out.tell() + len(block) > 512 * 1024**2:
                    raise ValueError("model exceeds size limit")
                out.write(block)


def install(profile, root=MODELS, *, source=None, offline=False):
    specs = manifest(profile)
    for name, (url, digest) in specs.items():
        dest = root / name
        if matches(dest, digest):
            print("verified", name, flush=True)
            continue
        if offline and not source:
            raise ValueError(f"Missing or corrupt model: {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as work:
            part = Path(work) / name.name
            if source:
                shutil.copyfile(source / name, part)
            else:
                for attempt in range(3):
                    try:
                        print("downloading", name, attempt + 1, flush=True)
                        fetch(url, part)
                        break
                    except httpx.HTTPError as exc:
                        if attempt == 2:
                            code = (
                                exc.response.status_code
                                if isinstance(exc, httpx.HTTPStatusError)
                                else type(exc).__name__
                            )
                            transient = isinstance(exc, httpx.TransportError) or (
                                isinstance(code, int) and (code in (408, 429) or code >= 500)
                            )
                            error = ModelNetworkError if transient else RuntimeError
                            raise error(
                                f"Download failed for {name} ({code}). See docs/deployment.md"
                            ) from None
                        time.sleep(2**attempt)
            if not matches(part, digest):
                raise ValueError(f"SHA-256 mismatch: {name}")
            os.replace(part, dest)
    print(f"{profile}: {len(specs)} files verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    requested = os.getenv("MOPIAN_MODELS", "standard")
    parser.add_argument(
        "--profile", choices=PROFILES, default="standard" if requested == "auto" else requested
    )
    parser.add_argument("--root", type=Path, default=MODELS)
    parser.add_argument("--source", type=Path, help="Read only from this pre-downloaded directory")
    parser.add_argument("--offline", action="store_true", help="Verify without a network request")
    opts = parser.parse_args()
    install(opts.profile, opts.root, source=opts.source, offline=opts.offline)
