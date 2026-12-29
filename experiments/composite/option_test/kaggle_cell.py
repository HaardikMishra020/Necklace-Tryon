import csv, glob, json, os, shutil, time, zipfile

OUT = "/kaggle/working/option_test"
ZIP = "/kaggle/working/option_test_results.zip"
os.makedirs(OUT, exist_ok=True)

found = glob.glob("/kaggle/input/**/jobs.json", recursive=True)
assert found, "jobs.json not found: add the option-test-inputs dataset to this notebook"
src = os.path.dirname(found[0])
jobs = json.load(open(found[0]))
for name in {i for j in jobs for i in j["images"]}:
    assert os.path.exists(f"{src}/{name}"), f"missing from the dataset: {name}"
    shutil.copy(f"{src}/{name}", f"/tmp/ComfyUI/input/{name}")

for n, job in enumerate(jobs, 1):
    target = f"{OUT}/{job['name']}.png"
    if os.path.exists(target):
        print(n, "already done:", job["name"])
        continue
    start = time.time()
    generate(job["images"], job["prompt"], seed=job["seed"], name=job["name"])
    seconds = round(time.time() - start, 1)
    made = sorted(glob.glob(f"/tmp/ComfyUI/output/{job['name']}_*.png"), key=os.path.getmtime)
    assert made, f"ComfyUI saved no image for {job['name']}"
    shutil.copy(made[-1], target)

    listing = f"{OUT}/option_runs.csv"
    new = not os.path.exists(listing)
    with open(listing, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["name", "seed", "box", "seconds", "images", "prompt"])
        w.writerow([job["name"], job["seed"], json.dumps(job["box"]), seconds, " | ".join(job["images"]), job["prompt"]])
    with zipfile.ZipFile(ZIP, "w") as z:
        for f in sorted(os.listdir(OUT)):
            z.write(f"{OUT}/{f}", f)
    print(f"--- {n}/{len(jobs)} done: {job['name']} ({seconds} s) ---")

print("Finished:", len(glob.glob(f"{OUT}/*.png")), "of", len(jobs))
