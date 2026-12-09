"""Every dataset of the rerun outputs against the 26 Nov outputs (Table 1, perturbed, force/∇·B diagnostics, weighted runs,
Appendix A steps): max |difference|, and the stop reason and step count from the logs."""
import glob, os, re
import h5py, numpy as np
B = "/mn/stornext/d9/data/harshm/HSEMHS/HSEMHS/out"
pairs = [(f"{B}/paper_252_timing_2026-11-26", f"{B}/paper_rerun_2026-11-27/main"),
         (f"{B}/weights_2026-11-27", f"{B}/paper_rerun_2026-11-27/weights")]
def walk(g, p=""):
    for k, v in g.items():
        if isinstance(v, h5py.Group): yield from walk(v, f"{p}{k}/")
        else: yield f"{p}{k}", v
def logsum(fn):
    if not os.path.exists(fn): return "-"
    s = open(fn, errors="replace").read()
    w = re.findall(r"WALL ([0-9.]+) s", s); st = re.findall(r"solve done in (\d+) steps", s); ex = re.findall(r"EXIT (\d+)", s)
    return f"wall {w[-1] if w else '?'} s, exit {ex[-1] if ex else '?'}, steps {st[-1] if st else '-'}"
for old, new in pairs:
    for fn in sorted(glob.glob(f"{new}/*.h5")):
        n = os.path.basename(fn); fo = f"{old}/{n}"
        if not os.path.exists(fo): print(f"{n:34s} (no 26 Nov file)"); continue
        worst, nd, nsame, ndiff = 0.0, "", 0, 0
        with h5py.File(fo) as a, h5py.File(fn) as b:
            for k, v in walk(b):
                if k not in a or v.dtype.kind not in "fiu": continue
                x, y = a[k][()], v[()]
                if np.shape(x) != np.shape(y): print(f"  {n}:{k} shape {np.shape(x)} vs {np.shape(y)}"); continue
                d = np.nanmax(np.abs(np.asarray(y, float) - np.asarray(x, float))) if np.size(x) else 0.0
                same = np.array_equal(x, y, equal_nan=True)
                nsame += same; ndiff += not same
                if d > worst: worst, nd = d, k
        print(f"{n:34s} datasets identical {nsame}, differing {ndiff}; max |Δ| {worst:.3g} ({nd})"
              f"   old: {logsum(fo[:-3] + '.log')} | new: {logsum(fn[:-3] + '.log')}")
for fn in sorted(glob.glob(f"{B}/paper_rerun_2026-11-27/main/*.failed.txt")):
    print(os.path.basename(fn), "|", open(fn).read().strip()[:300])
# Appendix A: steps.txt of every job
co, cn = f"{B}/control_2026-11-26", f"{B}/paper_rerun_2026-11-27/control"
same = diff = 0
for d in sorted(glob.glob(f"{cn}/*/steps.txt")):
    j = d.split("/")[-2]; o = f"{co}/{j}/steps.txt"
    if not os.path.exists(o): print("control", j, "no 26 Nov"); continue
    if open(o).read() == open(d).read(): same += 1
    else: diff += 1; print("control", j, "steps.txt differs")
print(f"control: {same} identical steps.txt, {diff} differing")
