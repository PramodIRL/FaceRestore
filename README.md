# FaceRestore

**Paint over part of a face, and FaceRestore fills it back in.**

### ▶ [Try the live demo](https://facerestore.salmonbay-35fb2f75.uaenorth.azurecontainerapps.io/)

![FaceRestore: the mouth is masked on the left, and the right panel compares the original with CodeFormer's fill using a before/after slider](docs/screenshots/restore-mouth.png)

*Left: the mouth is masked (white). Right: the slider compares the original ("Before") with the fill ("After").
The face is a CelebA-HQ sample that ships with the app.*

> The live demo runs on a small CPU container, so the first request after a quiet
> spell can take a little while.

## What it does

FaceRestore is a face **inpainting** web app. You load a photo, cover a region (an
eye, the nose, the mouth, or anything you paint with the brush), and a model fills
the hidden pixels. Before filling, the app finds the face and **aligns** it the same
way the model saw faces in training, then puts the result back into the original
photo. A slider compares the original with the result, and a menu switches between
models.

The app is **stateless**: nothing is stored on the server, and each request carries
its own image and mask.

## Key features

- **One-click face parts.** A face detector (YuNet) finds 5 landmarks. Buttons then
  mask both eyes, one eye, the nose, the mouth, the forehead, a cheek or the chin.
  The ellipses scale and tilt with the face.
- **Freehand brush** with mask and erase modes, brush size, overlay opacity, undo,
  redo, clear and fill.
- **Several models, one interface.** CodeFormer (the default), the 2019
  partial-convolution model, our fine-tuned model and LaMa all take the same input,
  so the app and the evaluation treat them the same way.
- **Before/after slider**, **Export** to save the result, **Upload** or a random
  **Sample** face.
- **Safe model loading.** Weights are downloaded with a SHA-256 check and loaded with
  `weights_only=True`, so a downloaded file cannot run code. Checkpoints store their
  own settings, so a model always runs the way it was trained.
- **Tests and CI.** pytest, plus a Docker build in CI that starts the app and fills a
  sample face.

## How it works

```
 Browser (HTML canvas + vanilla JS)
   │  1. load a photo
   │  2. find the face ───────►  POST /api/detect   → YuNet: box + 5 landmarks → 8 face-part ellipses
   │  3. paint or pick a part
   │  4. send image + mask ───►  POST /api/inpaint
   │                                  │
   │                                  ▼
   │               align the face to the model's template (5 landmarks)
   │               fill the hole with the chosen model
   │               warp the result back; keep every pixel outside the hole
   │               (holes outside the face, or no face found: fill the whole image)
   │  5. restored image ◄─────── PNG
```

**The models**

| Id | What it is |
|---|---|
| `codeformer` | [CodeFormer](https://github.com/sczhou/CodeFormer) face inpainting (S-Lab), trained on FFHQ. **The default**, because it scored best (see Results). |
| `facerestore` | Our model: a partial-convolution U-Net with a self-attention layer, fine-tuned on CelebA starting from `upstream`. |
| `upstream` | The 2019 partial-convolution model from [karfly/inpaint](https://github.com/karfly/inpaint), converted to our checkpoint format. |
| `lama` | [LaMa](https://github.com/advimman/lama) big-lama, trained on scenes (Places2). Optional; it smears faces, so it is ranked last. |

**Our model in plain words**

| Part | What it does |
|---|---|
| Partial convolution ([Liu et al., 2018](https://arxiv.org/abs/1804.07723)) | A normal convolution would treat the hole as real pixels. A partial convolution looks only at known pixels, and the hole shrinks layer by layer. |
| U-Net, 7 levels down and up | Shrinks the 256×256 image to a small summary, then rebuilds it; skip connections carry fine detail across. |
| Self-attention ([Zhang et al., 2018](https://arxiv.org/abs/1805.08318)) | On the 32×32 decoder map, every position can look at every other one, so one side of the face can inform the other. It starts at zero weight, so fine-tuning begins from exactly the `upstream` output. |
| Loss | L1 on the hole and on the known area, VGG-16 perceptual and style loss, and total variation at the hole border. An optional patch-GAN loss (`--adv-weight`, [Yu et al., 2019](https://arxiv.org/abs/1806.03589)) aims at sharper fills. |

**Training data.** CelebA aligned faces, cropped to 256×256 with landmarks by
`scripts/prepare_celeba.py`. The split follows the official CelebA partition, so test
faces are never seen in training. Training masks mix free-form strokes (45%), face
parts from each image's landmarks (40%) and boxes (15%), because users mask whole
eyes and mouths, not only thin lines.

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| Models | PyTorch (CPU in the app), torchvision VGG-16 for the losses | Standard for research-style models; VGG features give the perceptual and style losses. |
| Face detection | OpenCV YuNet (ONNX) | Small, fast on CPU, and gives the 5 landmarks needed for alignment and face-part masks. |
| Web server | Flask + Gunicorn | A few JSON and image routes; no database needed because the app is stateless. |
| Frontend | HTML canvas, vanilla JavaScript, CSS | Painting masks needs direct pixel access; no framework needed. |
| Evaluation | LPIPS, plus PSNR and SSIM in `facerestore/metrics.py` | LPIPS follows what people judge as similar, so it picks the default model. |
| Testing | pytest, GitHub Actions | Unit tests for the model, checkpoints, alignment and routes; CI also builds the Docker image and fills a sample face. |
| Packaging and hosting | Docker, Azure Container Apps | One image with the weights baked in, served on a small CPU container. |
| Training | Kaggle notebook (free T4 GPU) | `notebooks/kaggle_train.ipynb` prepares CelebA, scores the models, fine-tunes ours and scores it again. |

## Run it locally

With Docker:

```bash
git clone https://github.com/PramodIRL/FaceRestore.git
cd FaceRestore
docker compose up --build
```

Open http://localhost:8003. The build downloads the model weights and checks their
SHA-256 (see `scripts/fetch_weights.py`).

Without Docker:

```bash
pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
pip install -r requirements.txt
python scripts/fetch_weights.py
python -m app.server            # http://127.0.0.1:8003
```

Then click **Sample** (or **Upload**), pick a face part or paint with the brush, and
drag the slider on the right. **Model** in the top bar switches between the loaded
models. `FACERESTORE_DEFAULT_ENGINE` picks the default.

### API

| Method | Route | What it does |
|---|---|---|
| GET | `/` | The web app |
| GET | `/healthz` | Loaded models and the default |
| GET | `/api/engines` | Models for the menu |
| GET | `/api/sample` | A random sample face |
| POST | `/api/detect` | Faces, landmarks and face-part ellipses for an image |
| POST | `/api/inpaint` | Fill the masked area (`image`, `mask`, optional `engine`); returns a PNG |

### Run the tests

```bash
pip install -r requirements-train.txt     # after installing torch
python scripts/fetch_weights.py --only detector
pytest -q
```

14 tests: the partial convolution, checkpoint loading, that engines and the pipeline
only change pixels inside the hole (also when a face cannot be aligned), face
alignment, masks, and the Flask routes.

## Results

`evaluate.py` scores each model on held-out CelebA **test** faces with the same holes
for every model (fixed seeds), going through the same alignment path as the app. On
200 test faces (every 100th official test image), averaged over five mask kinds
(free-form, eyes, nose, mouth, large):

| Model | LPIPS ↓ | PSNR in the hole ↑ | SSIM ↑ |
|---|---|---|---|
| `upstream` (2019 partial convolution) | 0.0243 | 19.31 dB | 0.9706 |
| `codeformer` | **0.0154** | **21.39 dB** | **0.9771** |

**What this shows:** CodeFormer beats the 2019 model on all three measures, so it is
the default. The difference is easy to see on a large hole such as both eyes:

| CodeFormer: sharp eyes, but the eye colour changed | 2019 model: blurry fill |
|---|---|
| ![Both eyes masked, filled by CodeFormer: sharp, but brown instead of blue](docs/screenshots/eyes-codeformer.png) | ![Both eyes masked, filled by the 2019 partial-convolution model: blurry](docs/screenshots/eyes-upstream.png) |

```bash
python evaluate.py --data data/celeba256 --weights weights --limit 200
python evaluate.py --data data/celeba256 --engine ours=runs/ft1/best.pt --engine upstream=weights/upstream.pt
```

## Train it yourself

Training needs a GPU. `notebooks/kaggle_train.ipynb` runs the whole pipeline on a free
Kaggle GPU. By hand:

```bash
pip install -r requirements-train.txt   # plus torch for your GPU

# 1. CelebA aligned faces (parquet, ~1.4 GB) -> 256x256 crops + landmarks
#    https://huggingface.co/datasets/nielsr/CelebA-faces
python scripts/prepare_celeba.py --parquet-dir data/celeba_parquet --out data/celeba256 \
    --detector weights/face_detection_yunet_2023mar.onnx

# 2. Fine-tune from the upstream weights
python train.py --data data/celeba256 --init weights/upstream.pt --out runs/ft1

# 3. Score against the other models
python evaluate.py --data data/celeba256 --weights weights --engine ours=runs/ft1/best.pt
```

`train.py` uses mixed precision, validates every 2,000 steps, keeps the checkpoint
with the best LPIPS as `best.pt`, can resume (`--resume`), and can stop and save
before a time limit (`--max-minutes`, for Kaggle sessions). Copy `best.pt` to
`weights/facerestore.pt` to serve it.

## Limitations and what's next

| Limitation | What's next |
|---|---|
| Our fine-tuned model is not in the results table or the live demo yet: its weights are not published as a release. | Publish `facerestore.pt`, score it with `evaluate.py`, and add it to the table. |
| CodeFormer can change identity details, such as eye colour in the screenshot above. | Try conditioning on the visible eye, or train our model longer with the patch-GAN loss. |
| The evaluation uses 200 test faces. | Run `evaluate.py` with `--limit 2000` (the default). |
| CPU only in the app; one fill at a time per worker. | GPU inference, or a smaller model for faster fills. |
| CodeFormer's licence and CelebA's terms are non-commercial. | Keep the project for research and demos, or switch to permissively licensed models and data. |

## Project structure

```
FaceRestore/
├── facerestore/           # model, checkpoints, masks, alignment, losses, metrics, engines, pipeline
│   └── codeformer/        # CodeFormer network code (with its licence)
├── app/                   # Flask app (server.py) and the browser UI
├── scripts/               # CelebA preparation, weight download, legacy weight conversion
├── notebooks/             # Kaggle training and scoring notebook
├── tests/                 # pytest
├── train.py               # training
├── evaluate.py            # scoring
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml
```

## Team

Built by [Keshav Dhingra](https://github.com/keshavdhingra001) and
[Pramod Yadav](https://github.com/PramodIRL).

## Credits and licences

- Started from [karfly/inpaint](https://github.com/karfly/inpaint) (MIT); its model
  layout and released weights are used as `upstream`.
- [CodeFormer](https://github.com/sczhou/CodeFormer), S-Lab License 1.0
  (non-commercial). Network code copied in `facerestore/codeformer/` with its licence.
- [LaMa](https://github.com/advimman/lama), Apache-2.0, weights via the
  [IOPaint](https://github.com/Sanster/IOPaint) TorchScript export.
- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
  face detector, MIT.
- [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) is for non-commercial
  research only. Models trained on it carry that limit.
- Sample images in `app/static/samples` are from CelebA-HQ.

Code: MIT, see [LICENSE](LICENSE).
