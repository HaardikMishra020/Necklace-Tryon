# Necklace try-on

**Start the page:** double-click `start.bat`, then use http://localhost:8770. Close its window to stop it.
Add a necklace once, pick it, upload a person, get the portrait. Only this computer can open the page.

**With the Kaggle GPU (demo):** it cuts out new necklaces (needed to add one) and makes the necklace follow turned and tilted bodies much better. For each session:

1. Open a Kaggle notebook: GPU T4, Internet on, secret `HF_TOKEN` ticked. Paste `kaggle_gpu_cell.py` into one cell and run it. Leave it running.
2. When it says READY: **Run > Kaggle Jupyter Server**, copy the **VSCode Compatible URL**.
3. On the page, open **Kaggle GPU** (top right), paste it, press Connect. The dot turns green.

Keep that address private: it opens your notebook. It works for that session only. Without Kaggle the page still works, with the laptop's own reading of the body.

With Kaggle connected, each new person's photo (at most 2000 px) and each new necklace photo (at most 2400 px) goes to your notebook and is deleted there afterwards. Uploaded originals are not kept, but the finished portraits (`tryon-data/results`) and the analysed people (`tryon-data/people`) are. Delete those folders' contents to remove them.

# How it works

```
necklace photo --> 1 prepare --> saved necklace --+
                   (once)                         +--> 3 place --> full picture --> 4 finish (optional)
person photo ----> 2 read person -----------------+                                  Klein, on Kaggle
```

| Step | File | What it does | Models |
|---|---|---|---|
| 1a. Cut out necklace | `gpu_cutout.py`, on Kaggle `kaggle_gpu_cell.py` | Separates the necklace from its background. Skipped for a PNG that is already transparent | BiRefNet_HR (MIT), on a Kaggle GPU |
| 1b. Prepare necklace | `clean_cutout.py`, `prepare_necklace.py` | Removes leftover shadow, finds the line it hangs along, its pendant, stiff or flexible, material and depth | None: OpenCV (Hough circles) and own code, on the laptop. The face model only rejects photos of people |
| 2. Read person | `read_person.py` | Finds the face, scale, neck points, hair, skin, clothes, light direction and the turn of the body | MediaPipe Face Landmarker, MediaPipe Selfie Multiclass, MediaPipe Pose Landmarker |
| 2b. Body in 3D (optional) | `body3d.py`, `kaggle_link.py`, on Kaggle `kaggle_gpu_cell.py` | Finds the middle of the chest, where a chain rests, how far the body leans, and the chest a stiff necklace is laid on | SAM 3D Body (Meta's SAM licence), on a Kaggle GPU |
| 3. Place necklace | `place_necklace.py`, with a 3D body `loop3d.py` and `firm3d.py` | Lays the whole piece round the 3D body, puts hair in front, adds shadows. Without a 3D body: calculates the hang between two neck points. `light.py` matches the piece to the photo's light | PCT-Net for light (19 MB, Apache-2.0 from libcom; the original project is MPL-2.0). The rest is own calculations |
| 4. Finish (optional) | `klein/` | Cleans edges, contrast and metal colour | FLUX.3 Image Klein INT8 in ComfyUI, on Kaggle |

`app.py` and `page/index.html` are the page; `pipeline.py` runs steps 1 to 3. The page uses only its functions `prepare(photo, name)`, `try_on(person_photo, name)` and `prepared()`.
When a photo cannot be used, they raise `CannotUse`, with a message to show the user.

From the project folder:

```
tryon\.venv\Scripts\python tryon\pipeline.py prepare NECKLACE_PHOTO NAME
tryon\.venv\Scripts\python tryon\pipeline.py try PERSON_PHOTO NAME [worn_length_cm]
```

Necklaces are saved in `tryon-data/necklaces/NAME` (look at `check.jpg`), results in `tryon-data/results` (`full.jpg`).

- **Light:** PCT-Net's light and dark, with 25% of its warmth (`WARMTH` in `light.py`); colour and overall brightness stay the necklace's own.
- **Many necklaces at once:** run `kaggle_cutout_cell.py` on Kaggle (the same BiRefNet_HR). It gives one transparent PNG per photo; add each on the page like any photo and its cut-out is used. The six test necklaces use the same model.
- **Shadow clean-up:** `clean_cutout.py` removes leftover dark background shadow from such a cut-out, only when the background is clearly darker than the piece. `shadow_clean_up` in `necklace.json` says what it did.
- **Zoom on hover:** a switch above the finished portrait. Hovering shows that spot 2 to 8 times larger, taken from the full-size picture (`page/index.html`). The page before this is in `old-versions/2026-12-29-before-zoom`.
- **All the way round the 3D body:** with a 3D body, `loop3d.py` lets a chain or string of beads of its real length fall onto the body, and `firm3d.py` hangs a stiff collar from such a string as one firm piece. The body, hair and clothes hide what is behind them, so no neck points are needed (R247-R255). Made and judged on 20 people; not yet on unseen photos. Not solved: a body leaning far forward; the cord of the drop collar; a hand in front of the piece; a dark bit beside loose hair. Plain chains without beads or pendant, closed stiff loops, and people without a 3D body (Kaggle off) get the older way described below. `LOOP = False` in `place_necklace.py` switches back to it for everyone; the older files are in `old-versions/2026-12-31-before-3d-loop`.
- **Usual length:** 45 cm for chains and beads round the 3D body (`CHAIN_CM`), 38 cm for collars and for the older way (`LENGTH_CM`), which draws chains longer than they are.
- **Chain ends (older way):** `neck_ends.py` finds, on each side, the corner where the neck turns into the shoulder. The older search in `read_person.py` is only used when no corner is found.
- **Trained model for chain ends:** `neck_model.py` finds neck ends too (DINOv2-Small, trained on Kaggle, R232-R237). Every photo is read by the model and by the rules above; `ends.py` then picks for each necklace (next point). The model is left out when clothes cover the throat. **Non-commercial use only:** `models/neck_points.onnx` was trained on CelebAMask-HQ and DeepFashion-MultiModal, both for non-commercial research, so it must not go into a product (see `experiments/neck-points/README.md`). Without that file the rules are used for everything. The older files are in `old-versions/2026-12-30-before-neck-model`.
- **Ends stay hidden:** `ends.py` tries the model's and the rules' neck points, for every kind of necklace, and keeps the better one per end (chains prefer the model). It moves an end a little if needed, continues the piece until its full width is behind the neck, hair, shoulder or clothes, and checks the finished picture. If an end still stops on open skin or sits in an unlikely place, the page shows a warning; `ends` in `report.json` says what was done. Not solved: a hand beside the neck counts as skin of the neck; a tall collar sits high with a slight V (R243, R244). The older files are in `old-versions/2026-12-30-before-ends-fix`.
- **Chest middle:** with a 3D body, `place_necklace.py` puts the chain's lowest part on the middle of the chest and keeps the chain's length. Bodies leaning over 45 degrees (`FREE_LEAN`): straight down from the throat hollow, seen on one person only.
- **More GPU steps:** add a function to `TASKS` and its loader to `LOADERS` in `kaggle_gpu_cell.py`, add its words to `PLAIN` in `kaggle_link.py`, and call it with `kaggle_link.current().job(name, files, details)`.
- **Going back to before Kaggle, chain ends and AVIF:** the older files are in `old-versions/2026-12-29-before-kaggle`; empty `tryon-data/people` afterwards.
- **Going back to before cut-outs on Kaggle:** the older files, where the laptop cut necklaces out itself, are in `old-versions/2026-12-29-before-kaggle-cutout`.
- **AVIF photos** are opened with Pillow.
- **Clothes at the neck (older search):** where a shirt or collar reaches the neck, `read_person.py` puts the chain ends on the edge of the skin at that height (`under_clothes`), and `place_necklace.py` lets the new piece cover jewellery the person already wears. The body turn is skipped when its two readings are more than 20 degrees apart (`UNSTEADY`). The chain is still drawn over the edge of a shirt, not under it. The older files are in `old-versions/2026-12-29-before-neck-ends`.
- **People saved earlier** are read again when `READING` in `read_person.py` goes up. After going back to older files, empty `tryon-data/people` so everyone is read with them.
- **Which way up:** `prepare_necklace.py` turns a sideways or upside-down photo so the opening is at the top. On an even piece the ends are found by mirroring its halves, so a hanging stone cannot mislead it. If it is still unclear, the photo is refused. Closed-loop necklaces are not turned. The older files are in `old-versions/2026-12-29-before-direction-fix`.
- **Turned bodies:** `read_person.py` reads the body's turn from the shoulders (MediaPipe pose, photo and mirror image averaged) and `place_necklace.py` moves the front of a chain to match. No turn is used when the shoulders are not clear or the readings disagree; `body_turn_how` in `person.json` says why. For stiff necklaces see the next point. `FRONT_CM = 0` in `place_necklace.py` switches it off; the older files are in `old-versions/2026-12-29-before-body-turn`.
- **Stiff necklaces with a 3D body:** `collar3d.py` lays the piece on the 3D chest and looks through the photo's camera, so it turns and narrows with the body. Bodies leaning over 45 degrees, and people without a 3D body, get the older flat placement. The files before this are in `old-versions/2026-12-29-before-collar-3d`.
- **Tall collars:** `collar3d.py` rests a tall collar on the front of the neck, so its upper rows stay visible; the chin is not counted as neck, and low collars are not moved.
- **Hair at the neck ends:** where hair lies over the shoulder, or touches it beside a bare corner, `neck_ends.py` says so and `read_person.py` uses the older search for that end. Made on one person; needs more photos.
- **Pendants that were refused:** `prepare_necklace.py` no longer takes a chain touching the photo's edge, or the hole in a pendant, for the necklace's loop. A photo showing only the lowest part of a chain is refused unless the pendant's width is typed.
- **Going back to before these three:** the older files are in `old-versions/2026-12-30-before-hair-ends`.
- **Pendant width:** when the product photo cuts the chain off, type the pendant's width in mm while adding the necklace. Its size then stays fixed at every chain length, and `longer.py` continues the chain by repeating its own links. Without a width, the size is a guess or the photo is refused. The older files are in `old-versions/2026-12-30-before-pendant-width`.
- **Deleting a necklace:** pick it on the page and press Delete under the list. It is removed for good from `tryon-data/necklaces`; finished pictures stay. The tests use their own copies. The older files are in `old-versions/2026-12-30-before-delete`.
- **Shadows on the neck:** `light.py` (`on_skin`) darkens each part of the necklace as much as the bare skin beside it is darker than the same person's well lit skin. Only this ratio counts, not the skin shade itself. Skin that is naturally darker in one place, a tan line or a tattoo would be mistaken for shadow. `LOCAL = 0` together with `TINT = 0` switches it off. The older files are in `old-versions/2026-12-30-before-shadow-light`.
- **Chains of stones or beads:** `stones.py` finds the round stones and moves each in one piece, so none is bent, split or cut at the neck's edge. Used when the chain is at least 4 mm wide (`STONE_CM`) and round parts fill most of it (`FILLED`). A chain the photo cuts off goes on with copies of its own stones.
- **Size warning:** `size_doubt` in `place_necklace.py` compares the typed pendant width with the chain length and says when they do not fit, both when adding a necklace and when trying it on. The older files are in `old-versions/2026-12-30-before-stones`.
- **Before any change:** run `python tests/run.py full`; see `tests/README.md`.
- **Going back to before the clean-up:** the older files and the older gold pendant are in `old-versions/2026-12-29-before-shadow-clean-up`.
- **Going back to the older cut-outs:** copy a necklace's folder from `tryon-data/necklaces-old-cutouts-2026-12-29` over the one in `tryon-data/necklaces`.
- **Going back to the older lighting:** in `place_necklace.py`, change `finish="model"` to `finish="own"`. The complete older files are in `old-versions/2026-12-29-own-lighting`.
- **Step 4:** pack with `klein/pack_for_klein.py`, run `klein/kaggle_setup.ipynb`, then `klein/kaggle_cell.py`.
- **If the libraries are missing:** `python -m venv tryon\.venv`, then `tryon\.venv\Scripts\python -m pip install -r tryon\requirements.txt`
- **Chain length** means the real length of that necklace, so a longer one is also drawn with larger beads.
- **Assumed, not measured:** chains are 45 cm unless a length is given (38 cm in the older way); collars close round the neck at 38 cm (older way: 1.1 x the distance between the neck points).
