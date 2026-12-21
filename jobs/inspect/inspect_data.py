"""Inspect mounted X-ray datasets: layout, yaml class names, per-class instance counts."""
import os, glob, collections, subprocess, json

ROOT = "/kaggle/input"

def tree(path, depth=0, maxdepth=4):
    try:
        entries = sorted(os.scandir(path), key=lambda e: e.name)
    except Exception as e:
        print("  " * depth + f"! {e}"); return
    dirs = [e for e in entries if e.is_dir()]
    files = [e for e in entries if e.is_file()]
    exts = collections.Counter(os.path.splitext(f.name)[1].lower() for f in files)
    if files:
        print("  " * depth + f"[{len(files)} files {dict(exts.most_common(4))}] e.g. {[f.name for f in files[:3]]}")
    if depth >= maxdepth:
        if dirs: print("  " * depth + f"... {len(dirs)} subdirs")
        return
    for d in dirs[:15]:
        print("  " * depth + f"{d.name}/")
        tree(d.path, depth + 1, maxdepth)
    if len(dirs) > 15: print("  " * depth + f"... +{len(dirs)-15} more dirs")

def count_yolo(label_dir):
    c = collections.Counter(); n_files = 0; empty = 0
    for f in glob.glob(os.path.join(label_dir, "*.txt")):
        n_files += 1
        lines = [l for l in open(f).read().splitlines() if l.strip()]
        if not lines: empty += 1
        for l in lines:
            c[l.split()[0]] += 1
    return n_files, empty, dict(sorted(c.items(), key=lambda kv: int(float(kv[0]))))

for ds in sorted(os.listdir(ROOT)):
    base = os.path.join(ROOT, ds)
    print("\n" + "=" * 80 + f"\nDATASET {ds}")
    tree(base)
    for y in glob.glob(base + "/**/*.yaml", recursive=True) + glob.glob(base + "/**/*.yml", recursive=True):
        print(f"\n--- {y}\n" + open(y).read()[:1500])
    for jf in glob.glob(base + "/**/*.json", recursive=True)[:5]:
        sz = os.path.getsize(jf)
        print(f"\n--- json {jf} ({sz/1e6:.1f} MB)")
        if sz < 300e6:
            try:
                d = json.load(open(jf))
                if isinstance(d, dict) and "categories" in d:
                    cats = {c["id"]: c["name"] for c in d["categories"]}
                    cnt = collections.Counter(a["category_id"] for a in d.get("annotations", []))
                    print("images", len(d.get("images", [])), "anns", len(d.get("annotations", [])))
                    print({cats[k]: v for k, v in sorted(cnt.items())})
                else:
                    print(type(d), list(d)[:10] if isinstance(d, dict) else len(d))
            except Exception as e:
                print("json err", e)
    for ld in sorted(set(os.path.dirname(p) for p in glob.glob(base + "/**/*.txt", recursive=True))):
        n, empty, c = count_yolo(ld)
        if n > 20:
            print(f"\nLABELS {ld}: files={n} empty={empty} instances_per_class={c}")
    # non-dir single files (archives)
    for p in glob.glob(base + "/*"):
        if os.path.isfile(p) and os.path.getsize(p) > 100e6:
            print("\nBIG FILE", p, os.path.getsize(p) / 1e9, "GB")
            print(subprocess.run(["file", p], capture_output=True, text=True).stdout)
