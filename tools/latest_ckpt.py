"""Print the newest file matching a glob pattern (used by the chain scripts to find a fresh teacher checkpoint)."""
import glob, os, sys
files = [f for p in sys.argv[1:] for f in glob.glob(p, recursive=True)]
print(max(files, key=os.path.getmtime) if files else "NONE")
