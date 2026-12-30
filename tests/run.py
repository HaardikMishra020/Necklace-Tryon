"""Does a change break a result that was good before? Compares the code with the approved pictures.

    python tests/run.py quick               positions only, no pictures; after every edit
    python tests/run.py full                draws every case, one at a time; before a change goes into the app or to GitHub
    python tests/run.py necklaces           prepares the necklaces again, also fed in sideways
Options: --cases a,b   --code FOLDER (another copy of the app's code)   --out FOLDER

Exit code 0 when all pass. Failed cases get a picture with approved left, new right, in tryon-data/tests/last/.
Only the user approves a new reference: see approve.py.
"""
import argparse, inspect, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOX, EXPECTED = ROOT / "tryon-data/tests", ROOT / "tests/expected.json"
LIMITS = {"left end": 0.3, "right end": 0.3, "lowest point": 0.3, "width": 0.3, "missing": 3.0, "extra": 6.0, "look": 4.0}   # cm, except missing and extra: % of the necklace, and look: average colour difference
FREE_MB = 2560                                       # the laptop needs room: wait for this much free memory before each case


def wait_for_memory():
    for _ in range(48):
        try:
            free = int(subprocess.run(["powershell", "-NoProfile", "-Command", "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)"], capture_output=True, text=True).stdout)
        except (ValueError, OSError):
            return
        if free >= FREE_MB:
            return
        time.sleep(5)
    sys.exit(f"stopped: only {free} MB of memory is free; close something and run the tests again")


def person(name, work, necklace):
    """The person read by the code under test, with the saved 3D body, so Kaggle is not needed."""
    way = [rp.by_model(json.loads((necklace / "necklace.json").read_text()), pl.LENGTH_CM)] if hasattr(rp, "by_model") else []     # a copy with two methods picks one by necklace
    folder, photo = work / "-".join([name, *map(str, way)]), next((BOX / "people" / name).glob("photo.*"))
    if not folder.exists():
        rp.detect(photo, folder, *way)
        if body3d:
            shutil.copy(BOX / "people" / name / "body.npz", folder / "body.npz")
            body3d.add(pn.load(photo), folder)
    return folder, photo


def positions(folder, necklace):
    """Where the piece's line runs, in photo pixels."""
    q, info = json.loads((folder / "person.json").read_text()), json.loads((necklace / "necklace.json").read_text())
    worn = pl.round_body(folder, necklace) if hasattr(pl, "round_body") else None
    if worn:                                             # laid round the 3D body: its outermost points stand for the ends
        line = worn[3]; curve = np.stack([line[line[:, 0].argmin()], line[line[:, 1].argmax()], line[line[:, 0].argmax()]]) + np.array(q["crop_at"])
        return {"px_per_cm": q["px_per_cm"], "left end": curve[0].round(1).tolist(), "right end": curve[-1].round(1).tolist(), "lowest point": curve[1].round(1).tolist(), "width": round(float(np.ptp(curve[:, 0])), 1)}
    if hasattr(pl, "settle"):                            # the ends as they are drawn, after the app has corrected them
        q, laid, *_ = pl.settle(info, q, folder, necklace, pl.LENGTH_CM, cv2.imread(str(folder / "crop.png")), pl.layers_of(folder))
    else:
        laid = pl.on_chest(info, q, folder, necklace) if hasattr(pl, "on_chest") else None
    curve = laid["curve"] if laid else pl.place(info, q, pl.LENGTH_CM)[1]
    curve = curve + np.array(q["crop_at"])
    low = curve[curve[:, 1] > curve[:, 1].max() - 0.05 * q["px_per_cm"]].mean(0)
    return {"px_per_cm": q["px_per_cm"], "left end": curve[0].round(1).tolist(), "right end": curve[-1].round(1).tolist(), "lowest point": low.round(1).tolist(), "width": round(float(np.ptp(curve[:, 0])), 1)}


def draw(folder, photo, necklace, work, name):
    """The finished picture and what is visible of the necklace, both at the size of the photo."""
    need = pl.room(folder, necklace)
    area = rp.extend(photo, folder, work / f"{name}-area", need)
    pl.wear(area, necklace, work / f"{name}-out")
    x, y = json.loads((Path(area) / "person.json").read_text())["crop_at"]
    full = pn.load(photo)[..., :3].copy(); seen = np.zeros(full.shape[:2], np.uint8)
    for big, file in ((full, "result.png"), (seen, "mask.png")):
        m = cv2.imread(str(work / f"{name}-out" / file), 1 if big.ndim == 3 else 0); big[y:y + m.shape[0], x:x + m.shape[1]] = m
    return full, seen


def compare(new, old):
    unit, off = old["px_per_cm"], {}
    for k in ("left end", "right end", "lowest point"):
        off[k] = float(np.hypot(*np.subtract(new[k], old[k]))) / unit
    off["width"] = abs(new["width"] - old["width"]) / unit
    return off


def compare_pictures(full, seen, old_full, old_seen, unit):
    a, b, grow = seen > 128, old_seen > 128, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.15 * unit) + 1,) * 2)
    lost, extra = b & (cv2.dilate(a.astype(np.uint8), grow) == 0), a & (cv2.dilate(b.astype(np.uint8), grow) == 0)
    lab = [cv2.cvtColor(cv2.GaussianBlur(i, (0, 0), 0.1 * unit).astype(np.float32) / 255, cv2.COLOR_BGR2LAB) for i in (full, old_full)]
    return {"missing": 100 * lost.sum() / b.sum(), "extra": 100 * extra.sum() / b.sum(), "look": float(np.linalg.norm(lab[0] - lab[1], axis=2)[a | b].mean())}


def side_by_side(full, old_full, was, new, title, file):
    """Approved left, new right; below, both neck ends close up."""
    unit = was["px_per_cm"]; l, r, low = (np.array(was[k]) for k in ("left end", "right end", "lowest point"))
    left, right = min(l[0], low[0]), max(r[0], low[0]); mid, half = [(left + right) / 2], (right - left) / 2 + 3 * unit
    y0 = min(l[1], r[1]) - 3 * unit

    def cut(img, x0, y0, w, h, size):
        M = np.float32([[size[0] / w, 0, -x0 * size[0] / w], [0, size[1] / h, -y0 * size[1] / h]])
        return cv2.warpAffine(img, M, size, flags=cv2.INTER_AREA if size[0] < w else cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    cols = []
    for img, word in ((old_full, "approved"), (full, "new")):
        top = cut(img, mid[0] - half, y0, 2 * half, 2 * half, (700, 700)); e = 2.2 * unit
        ends = np.hstack([cut(img, p[0] - e, p[1] - e, 2 * e, 2 * e, (350, 350)) for p in (l, r)]); v = np.vstack([top, ends])
        for colour, thick in (((255, 255, 255), 5), ((0, 0, 0), 2)):
            cv2.putText(v, f"{word}: {title}", (10, 688), 0, 0.75, colour, thick)
        cols.append(v)
    file.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(file), np.hstack(cols), [cv2.IMWRITE_JPEG_QUALITY, 90])


def necklaces(names):
    """Prepared again as saved and turned a quarter: same kind, same line, right way up."""
    bad = 0
    for n in names:
        old = json.loads((BOX / "necklaces" / n / "necklace.json").read_text()); p = cv2.imread(str(BOX / "necklaces" / n / "product.png"), -1)
        for turn in (0,) if old["closed_loop"] else (0, 1):
            q = np.rot90(p, turn).copy(); info = pn.understand(q[..., :3].copy(), q[..., 3].copy()); problems = []
            if not info["closed_loop"]:
                l = np.array(info["line"]); x, y = (l[0] + l[-1]) / 2 - l.mean(0); back = int(np.round(np.degrees(np.arctan2(x, -y)) / 90)) % 4
                if (turn + back) % 4: problems.append(f"ends up turned by {(turn + back) % 4 * 90} degrees")
            if turn == 0:
                move = np.abs(np.array(info["line"]) - old["line"]).max() / old["width_px"] * 100
                if move > 2: problems.append(f"line moved by {move:.0f}% of its width")
                problems += [f"{k} changed" for k in ("kind", "closed_loop", "material") if info[k] != old[k]] + (["pendant changed"] if bool(info["pendant"]) != bool(old["pendant"]) else [])
            bad += bool(problems); print("FAIL" if problems else "pass", f"necklace {n}, fed in {'sideways' if turn else 'upright'}", *problems, sep="  ", flush=True)
    return bad


def main():
    cases, expected = json.loads((ROOT / "tests/cases.json").read_text()), json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
    names = args.cases.split(",") if args.cases else list(cases)
    if args.what == "full" and not args.one:             # each case in a program of its own, so its memory is given back
        bad = 0
        for n in names:
            wait_for_memory()
            run = subprocess.run([sys.executable, "-B", __file__, "full", "--one", "--cases", n, "--code", args.code, "--out", args.out], capture_output=True, text=True, encoding="utf-8", errors="replace")
            said = [l for l in run.stdout.splitlines() if l[:4] in ("pass", "FAIL", "new ")]
            print(said[0] if said else f"FAIL  {n}  did not finish: {(run.stderr.strip().splitlines() or ['no message'])[-1]}", flush=True)
            bad += run.returncode != 0
        return bad
    if args.what == "necklaces":
        return necklaces(sorted({cases[n]["necklace"] for n in names}))
    out, bad = Path(args.out), 0
    with tempfile.TemporaryDirectory() as tmp:
        for n in names:
            began = time.time(); c, was = cases[n], expected.get(n)
            necklace = BOX / "necklaces" / c["necklace"]; folder, photo = person(c["person"], Path(tmp), necklace); new = positions(folder, necklace); off = compare(new, was) if was else {}
            if args.what == "full":
                full, seen = draw(folder, photo, necklace, Path(tmp), n); to = out / n; to.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(to / "full.png"), full); cv2.imwrite(str(to / "seen.png"), seen); (to / "positions.json").write_text(json.dumps(new))
                if was:
                    ref = BOX / "approved" / n; old_full, old_seen = cv2.imread(str(ref / "full.png")), cv2.imread(str(ref / "seen.png"), 0)
                    off.update(compare_pictures(full, seen, old_full, old_seen, was["px_per_cm"]))
            wrong = [f"{k} off by {v:.1f} {'%' if k in ('missing', 'extra') else '' if k == 'look' else 'cm'} (limit {LIMITS[k]:g})" for k, v in off.items() if v > LIMITS[k]]
            if wrong and args.what == "full":
                side_by_side(full, old_full, was, new, n, out / f"{n}.jpg")
            bad += bool(wrong); waiting = "  (reference not approved yet)" if was and not was.get("approved") else ""
            print("FAIL" if wrong else "pass" if was else "new ", n + waiting, *(wrong or [" ".join(f"{k} {v:.2f}" for k, v in off.items())]), f"{time.time() - began:.0f} s", sep="  ", flush=True)
    return bad


if __name__ == "__main__":
    ask = argparse.ArgumentParser(); ask.add_argument("what", choices=["quick", "full", "necklaces"]); ask.add_argument("--cases"); ask.add_argument("--one", action="store_true", help=argparse.SUPPRESS); ask.add_argument("--code", default=str(ROOT / "tryon")); ask.add_argument("--out", default=str(BOX / "last")); args = ask.parse_args()
    sys.path.insert(0, args.code); sys.dont_write_bytecode = True
    import cv2, numpy as np
    cv2.setNumThreads(1)
    import place_necklace as pl, prepare_necklace as pn, read_person as rp
    body3d = __import__("body3d") if (Path(args.code) / "body3d.py").exists() else None
    failed = main()
    print("ALL PASS" if not failed else f"{failed} FAILED"); sys.exit(bool(failed))
