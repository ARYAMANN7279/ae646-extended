import glob, os, subprocess, sys, tarfile
from pathlib import Path
root = Path("/kaggle/temp/AE646"); root.mkdir(parents=True, exist_ok=True)
import shutil
t = glob.glob("/kaggle/input/**/ae646_redistribution_code.tar.gz", recursive=True)
if t:
    tarfile.open(t[0]).extractall(root)
else:  # Kaggle unpacks archive datasets on mount
    shutil.copytree(Path(glob.glob("/kaggle/input/**/src/redistribution/dual.py", recursive=True)[0]).parents[2], root, dirs_exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS="4")
rc = 0
for args in [['--data','egg','--arch','fno','--tag','_fno'],['--data','egg','--arch','unet','--tag','_unet'],['--data','spe10','--arch','fno','--transfer_egg','--tag','_egg_transfer_fno']]:  # pressure output versus stream-function output
    r = subprocess.run([sys.executable, "-u", "-m", "src.redistribution.dual"] + args + ["--out", "/kaggle/working"], cwd=root, env=env)
    print(args, "RC", r.returncode, flush=True); rc = rc or r.returncode
sys.exit(rc)
