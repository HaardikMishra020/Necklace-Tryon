"""How the app reads the two refused pendants. python why.py CODE_FOLDER OUT.jpg"""
import sys, cv2, numpy as np
sys.path.insert(0, sys.argv[1]); cv2.setNumThreads(1)
import prepare_necklace as pn
R = "tryon-data/test-photos/refused/"; tiles = []
for n in sys.argv[3:] or ("Pendant-PNG-Image.png", "images-cutout.png"):
    image, alpha = pn.read(R + n); alpha, note = pn.clean(image, alpha); k = 700 / max(alpha.shape)
    view = cv2.resize((image * (alpha[..., None] / 255.) + 225 * (1 - alpha[..., None] / 255.)).astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    print(n, "clean-up:", note)
    try:
        p, c, closed = pn.follow(alpha); cv2.polylines(view, [np.int32(p * k)], False, (255, 120, 0), 2); print("  first line: closed loop", closed, "ends", p[0].round(), p[-1].round())
        i = pn.understand(image, alpha); l = np.array(i["line"]); cv2.polylines(view, [np.int32(l * k)], False, (0, 0, 255), 3)
        print("  read as", i["kind"], "closed", i["closed_loop"], "pendant", i["pendant"], "band %.0f of %.0f px" % (i["band_px"], i["width_px"]), i["warnings"])
    except SystemExit as e: print("  refused:", e)
    try: pn.analyse(R + n, "experiments/pendants/out-" + n[:4]); print("  ADDED")
    except SystemExit as e: print("  THE APP SAYS:", e)
    t = np.full((700, 700, 3), 255, np.uint8); t[:view.shape[0], :view.shape[1]] = view[:700, :700]; tiles.append(t)
cv2.imwrite(sys.argv[2], np.hstack(tiles))
