import glob, os, subprocess, sys, tarfile
from pathlib import Path
root = Path("/kaggle/temp/AE646"); root.mkdir(parents=True, exist_ok=True)
tarfile.open(glob.glob("/kaggle/input/**/ae646_redistribution_code.tar.gz", recursive=True)[0]).extractall(root)
env = dict(os.environ, OMP_NUM_THREADS="4")
args = ['step2', '--protocol', 'ho_bypass']
r = subprocess.run([sys.executable, "-u", "-m", "src.redistribution.run"] + args + ["--out", "/kaggle/working"], cwd=root, env=env)
print("RC", r.returncode); sys.exit(r.returncode)
