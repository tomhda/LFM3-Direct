import subprocess,sys,shutil
from pathlib import Path
from msvc_env import compiler_environment
env=compiler_environment()
cl=shutil.which("cl.exe",path=next(v for k,v in env.items() if k.upper()=="PATH"))
p=Path('local')
subprocess.run([cl,"/nologo","/EHsc","/std:c++20","/O2","/MD","/DNDEBUG","/D__WINDOWS__","/Zc:__cplusplus","/DWIN32_LEAN_AND_MEAN","/I"+str(p/'xheaders/src/runtime_src/core/include'),"host.cpp",str(p/'xrt_coreutil.lib')],env=env,check=True)
