# Tests: does a change break a result that was good before?

Ten fixed pairs of person and necklace (`cases.json`), each there for a reason. The code under test reads the person and places the necklace again; the result is compared with the approved one.

| Command (in the project folder) | What it does |
|---|---|
| `tryon\.venv\Scripts\python tests\run.py quick` | Positions only: both neck ends, lowest point, width. After every edit |
| `tryon\.venv\Scripts\python tests\run.py full` | Also draws every picture, one at a time: missing or extra parts and overall look. Before a change goes into the app or to GitHub |
| `tryon\.venv\Scripts\python tests\run.py necklaces` | Prepares the necklaces again, also fed in sideways |

- `--cases a,b` runs only some cases; `--code FOLDER` tests another copy of the app's code.
- A failed full case gets a picture in `tryon-data/tests/last/`: approved left, new right, both ends enlarged.
- Limits are at the top of `run.py` (`LIMITS`).
- **A failure means "changed", not always "worse".** The user decides. If the new one is better it becomes the reference with `approve.py`, only after the user has seen it.
- Every bug the user finds becomes a new case.
- Photos and pictures stay on the laptop (`tryon-data/tests`); only code and numbers are here. Kaggle is not needed: the 3D bodies are saved with the photos, and the cut-outs with the necklaces. So the tests do not check the Kaggle link or the cut-out.
