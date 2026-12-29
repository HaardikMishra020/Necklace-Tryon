# Automatic try-on

No tracing, marking or per-necklace settings. Python: `composite\auto\.venv\Scripts\python`

1. `necklace.py PHOTO composite\library\NAME`: prepare a necklace once, before anyone tries it on. Look at `check.jpg`.
2. `detect.py PHOTO PERSON_FOLDER`: analyse the user's photo.
3. `wear.py PERSON_FOLDER composite\library\NAME RESULT_FOLDER [worn_length_cm]`: place it. `report.json` lists doubts.
4. `finish.py OUT_ZIP "PERSON|NECKLACE|RESULT" ...`: pack results for Klein (`kaggle/klein_general_finish_cell.py`).

Each step refuses photos it cannot read reliably. `old/` holds the earlier hand-marked version (R116).
