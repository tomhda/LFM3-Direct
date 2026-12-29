"""Build the NPU kernels, their instruction streams and engine.dll into build/.

Usage: python build.py [npu] [engine] [archive]
archive: the zip file with the built files for a release"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from download import ARCHIVE, LOCAL, RELEASE, fetch

ROOT = Path(__file__).resolve().parent
OUT, WORK, XRT = ROOT / "build", ROOT / "build/npu", LOCAL / "xrt_sdk/xrt"
XRT_SDK = ("https://github.com/Xilinx/XRT/releases/download/2.21.75/xrt_windows_sdk.zip",
           "ccc244c2c423588972ade76142cdc01049477aaa39a35be97e782b97eb7c5295")
# source, object file, definitions
KERNELS = [("lfm3", "lfm3"), ("prefill", "prefill"), *(("prompt", f"prompt{k}", f"-DSECOND={k}", f"-DRUN=run{k}") for k in range(2))]
# graph, instruction stream, xclbin, arguments of the graph; engine.cpp checks the same numbers.
# lfm3: chunks between cores, chunks per core, result rounds of a token. prompt: pieces per pair, result groups per core.
# prefill: the step, chunks of 128 tokens, then the passes of a product or marks for the lengths of the keys.
STREAMS = [
    ("graph", "first", "lfm3", 526, 526, 65),
    ("graph", "middle", None, 477, 477, 61),
    ("graph", "last", None, 949, 949, 304),
    ("graph", "last_no_head", None, 949, 449, 54),
    ("prompt_graph", "prompt_first", "prompt", 1052, 19),
    ("prompt_graph", "prompt_middle", None, 952, 15),
    ("prompt_graph", "prompt_last", None, 502, 8),
    ("prompt_graph", "follow_last", None, 896, 8),
    ("prompt_graph", "follow_head", None, 680, 88),
    ("prompt_graph", "tap_middle", None, 985, 19),
    ("prompt_graph", "tap_last", None, 535, 12),
    ("prompt_graph", "tap_follow_last", None, 929, 12),
    ("prompt_graph", "draft_first", None, 73, 11),
    ("prompt_graph", "draft_middle", None, 404, 11),
    ("prompt_graph", "draft_last", None, 339, 4),
    ("prompt_graph", "draft_context", None, 120, 18),
    ("prompt_graph", "draft_join", None, 97, 15),
    ("prefill_graph", "prefill_convolution", "prefill", "product", 1, 6),
    ("prefill_graph", "prefill_queries", None, "product", 1, 4),
    ("prefill_graph", "prefill_output", None, "product", 1, 2),
    ("prefill_graph", "prefill_attention", None, "attention", 1, 101),
    ("prefill_graph", "prefill_feed_forward", None, "feed_forward", 1),
    ("prefill_graph", "prefill_convolution2", None, "product", 2, 6),
    ("prefill_graph", "prefill_queries2", None, "product", 2, 4),
    ("prefill_graph", "prefill_output2", None, "product", 2, 2),
    ("prefill_graph", "prefill_attention2", None, "attention", 2, 101, 107),
    ("prefill_graph", "prefill_feed_forward2", None, "feed_forward", 2),
]


def run(*command, **options):
    done = subprocess.run([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", **options)
    if done.returncode:
        raise SystemExit(f"{done.stdout}\nfailed: {' '.join(map(str, command))}")
    return done.stdout


def xrt():
    """Headers, import library and xclbinutil from the XRT SDK of AMD."""
    if not (XRT / "xclbinutil.exe").is_file():
        archive = fetch("xrt_windows_sdk.zip", *XRT_SDK)
        with zipfile.ZipFile(archive) as z:
            z.extractall(LOCAL, [n for n in z.namelist() if n.startswith(("xrt_sdk/xrt/include/xrt/", "xrt_sdk/xrt/license/")) or
                                 n in ("xrt_sdk/xrt/lib/xrt_coreutil.lib", "xrt_sdk/xrt/xclbinutil.exe")])
        archive.unlink()


def npu():
    if not find_spec("mlir_aie") or not find_spec("aie"):
        raise SystemExit("mlir-aie is missing: pip install -r requirements-build.txt")
    if not str(WORK).isascii() or " " in str(WORK):
        raise SystemExit(f"The linker of the NPU kernels needs a folder without spaces and with ASCII characters only: {ROOT}")
    mlir_aie = Path(find_spec("mlir_aie").submodule_search_locations[0])
    peano = mlir_aie.parent / "llvm-aie"
    WORK.mkdir(parents=True, exist_ok=True)
    run(sys.executable, ROOT / "npu/product.py", WORK / "product.s")
    run(sys.executable, ROOT / "npu/prefill_product.py", WORK / "prefill.s")

    def kernel(name, out, *defines):
        # The macro skips the part of the AIE API that needs the headers of Vitis.
        run(peano / "bin/clang++.exe", "-O2", "-std=c++20", "--target=aie2p-none-unknown-elf", "-DNDEBUG", "-D__AIE_API_AIE_ADF_HPP__", "-w",
            f"-I{mlir_aie / 'include'}", f"-I{WORK}", "-c", *defines, ROOT / f"npu/{name}.cc", "-o", WORK / f"{out}.o")

    def stream(graph, name, xclbin, *shape):
        (WORK / f"{name}.mlir").write_text(run(sys.executable, ROOT / f"npu/{graph}.py", *shape), encoding="utf-8")
        # The FIFO loops run a count read at run time, so they cannot be unrolled.
        run(mlir_aie / "bin/aiecc.exe", "-j", "2", "--dynamic-objFifos", f"--peano={peano}", f"--xclbinutil-path={XRT / 'xclbinutil.exe'}",
            *(["--get-xclbin", f"--xclbin-name={OUT / xclbin}.xclbin"] if xclbin else []),
            "--get-npu-insts", f"--npu-insts-name={OUT / name}.bin", f"{name}.mlir", cwd=WORK)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda k: kernel(*k), KERNELS))
        list(pool.map(lambda s: stream(*s), STREAMS))


def msvc():
    """The environment of the x64 compiler of Visual Studio."""
    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    found = finder.is_file() and run(finder, "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                     "-property", "installationPath", "-utf8").strip()
    if not found:
        raise SystemExit("Visual Studio Build Tools with the C++ x64 tools are missing")
    script = Path(found) / "VC/Auxiliary/Build/vcvars64.bat"
    text = subprocess.run(f'cmd.exe /d /u /s /c ""{script}" >nul && set"', stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          check=True).stdout.decode("utf-16le")
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line[1:])


def engine():
    env = msvc()
    cl = shutil.which("cl.exe", path=next(v for k, v in env.items() if k.upper() == "PATH"))
    run(cl, "/nologo", "/LD", "/EHsc", "/std:c++20", "/O2", "/MD", "/openmp", "/arch:AVX512", "/fp:contract", "/utf-8", "/DNDEBUG",
        "/D__WINDOWS__", "/DWIN32_LEAN_AND_MEAN", "/Zc:__cplusplus", f"/I{XRT / 'include'}", ROOT / "engine/engine.cpp",
        XRT / "lib/xrt_coreutil.lib", f"/Fo{OUT}\\", f"/Fe{OUT / 'engine.dll'}", env=env)


def built():
    return sorted(p for p in OUT.iterdir() if p.suffix in (".xclbin", ".bin", ".dll"))


def archive():
    with zipfile.ZipFile(OUT / ARCHIVE, "w", zipfile.ZIP_DEFLATED) as z:
        for path in [*built(), ROOT / "LICENSE", ROOT / "NOTICE"]:
            z.write(path, path.name)
        z.write(XRT / "license/LICENSE", "LICENSE-XRT")
    print(ARCHIVE, hashlib.sha256((OUT / ARCHIVE).read_bytes()).hexdigest())


if __name__ == "__main__":
    parts = sys.argv[1:] or ["npu", "engine"]
    OUT.mkdir(exist_ok=True)
    xrt()
    for part in parts:
        {"npu": npu, "engine": engine, "archive": archive}[part]()
    RELEASE.unlink(missing_ok=True)  # download.py keeps files that were built here
    print("built:", *(p.name for p in built()))
