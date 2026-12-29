# Finish the p1 composite with shaped teardrops (1 image, same prompt and seed as lit_p1_wide_seed1). Run cells 1-6 first.
# Earlier results in this session are added to the zip, for comparison.
import glob, json, os, shutil, subprocess, sys, time, zipfile
from IPython.display import FileLink, display

SAVE = "/kaggle/working/auto_finish"
ZIP = "/kaggle/working/klein_shaped_results.zip"
os.makedirs(SAVE, exist_ok=True)

found = glob.glob("/kaggle/input/**/shaped-jobs.json", recursive=True)
if not found:
    raise SystemExit("shaped-jobs.json not found: add shaped-finish-inputs.zip as a dataset to this notebook")
src = os.path.dirname(found[0])
jobs = json.load(open(found[0]))
missing = sorted({i for j in jobs for i in j["images"] if not os.path.exists(f"{src}/{i}")})
if missing:
    raise SystemExit(f"Missing from the dataset: {missing}")
for name in {i for j in jobs for i in j["images"]}:
    shutil.copy(f"{src}/{name}", f"/tmp/ComfyUI/input/{name}")

def free_gb():
    line = next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
    return round(int(line.split()[1]) / 1e6, 1)

def restart_comfy():
    """Stop every running ComfyUI, then start one clean copy. generate() watches the name 'server'."""
    global server, log
    subprocess.run(["pkill", "-9", "-f", "main.py --listen 127.0.0.1 --port 8188"])
    time.sleep(5)
    log = open("/tmp/comfy.log", "w")
    server = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188", "--cuda-device", "0"],
                              cwd="/tmp/ComfyUI", stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):
        if server.poll() is not None:
            break
        try:
            get("/system_stats")
            print("ComfyUI restarted,", free_gb(), "GB memory free")
            return
        except Exception:
            time.sleep(2)
    raise SystemExit("ComfyUI did not start:\n" + open("/tmp/comfy.log").read()[-3000:])

def why():
    code = server.poll()
    reason = {None: "still running", -9: "killed, almost always out of memory"}.get(code, "stopped by itself")
    return f"server exit code {code} ({reason}), {free_gb()} GB memory free"

if server.poll() is not None:          # only restart if it has stopped
    restart_comfy()
for n, job in enumerate(jobs, 1):
    target = f"{SAVE}/{job['name']}.png"
    if os.path.exists(target):
        print(n, "already done:", job["name"])
        continue
    for attempt in (1, 2):
        try:
            generate(job["images"], job["prompt"], seed=job["seed"], name=job["name"])
            break
        except Exception as err:          # the server went away, or the job failed
            print(f"{job['name']}, try {attempt} failed: {why()}\n{str(err)[-1500:]}")
            if attempt == 2:
                raise SystemExit("Failed twice. Copy everything printed above and send it to Claude.")
            restart_comfy()
    made = [p for folder in (OUT, "/tmp/ComfyUI/output") for p in glob.glob(f"{folder}/{job['name']}_*.png")]
    if not made:
        raise SystemExit(f"No image was saved for {job['name']}")
    shutil.copy(max(made, key=os.path.getmtime), target)
    with zipfile.ZipFile(ZIP, "w") as z:          # rewritten after every image, so nothing is lost
        z.write(found[0], "shaped-jobs.json")
        for f in sorted(os.listdir(SAVE)):
            z.write(f"{SAVE}/{f}", f)
    print(f"--- {n}/{len(jobs)} done: {job['name']} ---")

os.chdir("/kaggle/working")
display(FileLink("klein_shaped_results.zip"))
