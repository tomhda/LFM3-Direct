import shutil, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from msvc_env import compiler_environment

env = compiler_environment()
cl = shutil.which("cl.exe", path=next(v for k, v in env.items() if k.upper() == "PATH"))
out = root / "build"
out.mkdir(exist_ok=True)
subprocess.run([cl, "/nologo", "/LD", "/EHsc", "/std:c++20", "/O2", "/MD", "/openmp", "/arch:AVX512", "/fp:contract", "/utf-8",
                "/DNDEBUG", "/D__WINDOWS__", "/DWIN32_LEAN_AND_MEAN", "/Zc:__cplusplus", "/wd4819",
                f"/I{root / 'local/xheaders/src/runtime_src/core/include'}", str(root / "engine/engine.cpp"),
                str(root / "local/xrt_coreutil.lib"), f"/Fo{out}\\", f"/Fe{out / 'engine.dll'}"], env=env, check=True)
