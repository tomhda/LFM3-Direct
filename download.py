"""Download the weights and the tokenizer of LFM3-1.7B into local/ (1.1 GB), and the prebuilt files of this version into build/.

--draft: also the draft model LFM3-1.7B-DFlash2 (232 MB)"""
import hashlib
from pathlib import Path
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
LOCAL, BUILD = ROOT / "local", ROOT / "build"
FILES = {
    "model.gguf": ("https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-QAD-Q4_0.gguf",
                   "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"),
    "tokenizer.json": ("https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/f72dfe953f534820b0cbbbff63b003fd2d43ced5/tokenizer.json",
                       "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701"),
}
DRAFT = ("https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/resolve/d061c25fbbc1c516a1e0ff077e0195bf860d2277/LFM3-1.7B-DFlash2-Q4_0.gguf",
         "21f902addbb3c402f022a63fc2b06f94393eccc091de3c9da7f61451ddd63707")
VERSION, ARCHIVE = "v0.2.0", "lfm3-direct-win-x64.zip"
PREBUILT = (f"https://github.com/tomhda/LFM3-Direct/releases/download/{VERSION}/{ARCHIVE}", "f16f98265b0e5809276fe9e1675f5fcef1a0cce9a4dd36cf41dae2e42bf3bce9")
RELEASE = BUILD / "release.txt"  # the version of the prebuilt files in build/


def fetch(name, url, sha256):
    """Download `url` to local/`name` unless it is there, and check its hash."""
    path = LOCAL / name
    if path.is_file():
        return path
    LOCAL.mkdir(exist_ok=True)
    part, digest, done = path.with_name(name + ".part"), hashlib.sha256(), 0
    with urllib.request.urlopen(url) as source, part.open("wb") as out:
        total = int(source.headers["Content-Length"])
        while block := source.read(1 << 20):
            out.write(block)
            digest.update(block)
            done += len(block)
            if sys.stdout.isatty():
                print(f"\r{name}: {done >> 20} / {total >> 20} MB", end="", flush=True)
    print(f"\r{name}: {done >> 20} MB" + " " * 12)
    if digest.hexdigest() != sha256:
        part.unlink()
        raise SystemExit(f"{name}: the SHA-256 does not match")
    part.replace(path)
    return path


def prebuilt():
    """The NPU kernels and engine.dll, unless build.py has built them here."""
    if (BUILD / "engine.dll").is_file() and (not RELEASE.is_file() or RELEASE.read_text() == VERSION):
        return
    archive = fetch(ARCHIVE, *PREBUILT)
    with zipfile.ZipFile(archive) as z:
        z.extractall(BUILD)
    archive.unlink()
    RELEASE.write_text(VERSION)


if __name__ == "__main__":
    for name, source in FILES.items():
        fetch(name, *source)
    if "--draft" in sys.argv[1:]:
        fetch("draft.gguf", *DRAFT)
    prebuilt()
