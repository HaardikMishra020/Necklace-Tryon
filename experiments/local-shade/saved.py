"""Before/after on a person already read by the page. python saved.py CODE PERSON_FOLDER NECKLACE OUT"""
import sys, json, cv2; from pathlib import Path
sys.path.insert(0, sys.argv[1]); sys.dont_write_bytecode = True; cv2.setNumThreads(1)
import place_necklace as pl
print({k: v for k, v in pl.wear(*sys.argv[2:5], 38).items() if k in ("brightness", "warnings")})
