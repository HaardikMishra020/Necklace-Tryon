# The neck-point model

It marks the two points where a necklace goes behind the neck. The app uses it for pendants, chains and beads (`tryon/neck_model.py`).

## Not for commercial use

The model file `tryon/models/neck_points.onnx` was trained on two photo sets that are for **non-commercial research only**. Treat the model the same way: research and trials, never a product. A product needs a model trained on photos with the right permissions. The photos are not in this repository and may not be passed on; get them from their authors.

## Datasets

| Dataset | Used for | Photos used | Terms |
|---|---|---|---|
| [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ) | Portraits; its hand-made necklace outlines give the points | 1,656 | Non-commercial research; no sharing of the photos |
| [DeepFashion-MultiModal](https://github.com/yumingj/DeepFashion-MultiModal) | Fashion photos with the whole chain in view; its outlines give the points and the chain's drop | 2,378 | The same |

| Photos | Learn | Check | Test |
|---|---|---|---|
| Portraits | 1,254 | 207 | 195 |
| Fashion | 1,795 | 293 | 292 |

Fashion counts can include one photo twice, when the person wears a short and a long chain. The necklace is painted out before the model sees a photo.

Starting point: [DINOv2-Small](https://huggingface.co/facebook/dinov2-small) by Meta.

Papers: Lee et al., *MaskGAN: Towards Diverse and Interactive Facial Image Manipulation*, CVPR 2020 (CelebAMask-HQ). Jiang et al., *Text2Human: Text-Driven Controllable Human Image Generation*, ACM Transactions on Graphics 2022 (DeepFashion-MultiModal). Liu et al., *DeepFashion*, CVPR 2016.

## How it was trained

| Step | File | Where |
|---|---|---|
| 1. Portraits with a usable necklace, points marked | `cell_1_data.py` | Kaggle |
| 2. Fashion photos with a usable necklace | `cell_1b_deepfashion.py`, `fetch_parts.py` | Kaggle, laptop |
| 3. Clean chain lengths, line the faces up | `lengths.py`, `line_up.py` | Laptop |
| **4. Train the model in the app** | **`cell_2b_train.py`** | **Kaggle, one T4 GPU, about 22 minutes** |
| 5. Turn it into the app's file | `to_onnx.py` | Laptop |

`cell_2_train.py` trained the first model, on portraits only. The app does not use it.

## How good it is

- Unseen photos: usually 0.39 cm off on portraits and 0.33 cm on fashion photos.
- 8 of our own people wearing real chains: 0.43 cm on average, the app's rules 1.11 cm (R233 in `FINDINGS.md`).
- **Weak:** it did not learn that a choker sits higher than a long chain, so collars and chokers keep the rules. The fashion photos show almost no brown or dark skin (3% and 0%; portraits 19% and 7%, rough counts). Turtlenecks and hair over the neck can mislead it.
