"""Build the 6-class hazard dataset from PIDray (YOLO format, mounted from Kaggle).

PIDray classes -> our classes:
  Gun -> firearm, Bullet -> ammunition, Knife -> knife,
  Baton/Pliers/Hammer/Scissors/Wrench -> tool_weapon,
  Powerbank -> powerbank, Sprayer/Lighter -> flammable, HandCuffs -> dropped (not a hazard).

Train subset: every image containing a rare class (firearm, ammunition, knife) is kept,
then the rest is filled at random up to --train-size. Files are copied to local disk
with many threads because the /kaggle/input mount has high per-file latency.
"""
import argparse, collections, glob, json, os, random, shutil, time
from concurrent.futures import ThreadPoolExecutor

NAMES = ["firearm", "ammunition", "knife", "tool_weapon", "powerbank", "flammable"]
# PIDray order: Baton Pliers Hammer Powerbank Scissors Wrench Gun Bullet Sprayer HandCuffs Knife Lighter
MAP = {0: 3, 1: 3, 2: 3, 3: 4, 4: 3, 5: 3, 6: 0, 7: 1, 8: 5, 9: None, 10: 2, 11: 5}
RARE = {0, 1, 2}


def find_src(given=None):
    if given:
        return given
    for root in ("/kaggle/input", "/content/data", "."):
        hits = glob.glob(f"{root}/**/xray-contraband-yolo/data.yaml", recursive=True) or \
               glob.glob(f"{root}/**/data.yaml", recursive=True)
        hits = [h for h in hits if os.path.isdir(os.path.join(os.path.dirname(h), "train", "labels"))]
        if hits:
            return os.path.dirname(hits[0])
    raise SystemExit("PIDray YOLO data not found; pass --src")


def read_labels(path):
    out = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 5:
                new = MAP.get(int(float(p[0])))
                if new is not None:
                    out.append(f"{new} {' '.join(p[1:])}")
    return out


def load_split(src, split, pool):
    lbl_files = sorted(glob.glob(f"{src}/{split}/labels/*.txt"))
    t = time.time()
    labels = list(pool.map(read_labels, lbl_files))
    print(f"[prep] read {len(lbl_files)} {split} labels in {time.time()-t:.0f}s", flush=True)
    items = []
    for lf, lab in zip(lbl_files, labels):
        stem = os.path.splitext(os.path.basename(lf))[0]
        items.append((stem, lab))
    return items


def write_split(src, dst, split, items, pool):
    os.makedirs(f"{dst}/{split}/images", exist_ok=True)
    os.makedirs(f"{dst}/{split}/labels", exist_ok=True)

    def one(it):
        stem, lab = it
        img = f"{src}/{split}/images/{stem}.png"
        shutil.copyfile(img, f"{dst}/{split}/images/{stem}.png")
        with open(f"{dst}/{split}/labels/{stem}.txt", "w") as f:
            f.write("\n".join(lab) + ("\n" if lab else ""))

    t = time.time()
    list(pool.map(one, items))
    print(f"[prep] copied {len(items)} {split} images in {time.time()-t:.0f}s", flush=True)


def stats(items):
    c = collections.Counter(int(l.split()[0]) for _, lab in items for l in lab)
    neg = sum(1 for _, lab in items if not lab)
    return {NAMES[k]: c.get(k, 0) for k in range(len(NAMES))} | {"negatives(no hazard)": neg, "images": len(items)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="/tmp/hazard")
    ap.add_argument("--train-size", type=int, default=20000)
    ap.add_argument("--val-size", type=int, default=2000)
    ap.add_argument("--test-size", type=int, default=0, help="0 = full test split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--src", default=None, help="folder with data.yaml + train/val/test")
    ap.add_argument("--out", default="/kaggle/working", help="where dataset_stats.json goes")
    a = ap.parse_args()
    random.seed(a.seed)
    src = find_src(a.src)
    print("[prep] source:", src, flush=True)
    shutil.rmtree(a.dst, ignore_errors=True)  # never mix files from an earlier (smoke) build

    with ThreadPoolExecutor(64) as pool:
        splits = {}
        for split, size in (("train", a.train_size), ("val", a.val_size), ("test", a.test_size)):
            items = load_split(src, split, pool)
            print(f"[prep] full {split}:", json.dumps(stats(items)), flush=True)
            if split == "train" and size and size < len(items):
                is_rare = lambda it: any(int(l.split()[0]) in RARE for l in it[1])
                rare = [it for it in items if is_rare(it)]
                rest = [it for it in items if not is_rare(it)]
                random.shuffle(rare); random.shuffle(rest)
                items = (rare[:size] + rest)[:size]
            elif size and size < len(items):
                items = random.sample(items, size)
            splits[split] = items
            print(f"[prep] used {split}:", json.dumps(stats(items)), flush=True)
            write_split(src, a.dst, split, items, pool)

    with open(f"{a.dst}/data.yaml", "w") as f:
        f.write(f"path: {a.dst}\ntrain: train/images\nval: val/images\ntest: test/images\n")
        f.write(f"names: {json.dumps(NAMES)}\n")
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/dataset_stats.json", "w") as f:
        json.dump({k: stats(v) for k, v in splits.items()}, f, indent=1)
    print("[prep] done ->", a.dst, flush=True)


if __name__ == "__main__":
    main()
