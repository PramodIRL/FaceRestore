# FaceRestore

**Hide part of a face, and a deep learning model paints it back in.**

![FaceRestore: the mouth region is masked on the left and filled in by the model on the right, with a before/after slider](docs/screenshots/restore-mouth.png)

*Left: the mouth is masked. Right: the slider compares the original ("Before") with the model's fill ("After").*

## What it does

FaceRestore is a face **inpainting** web app. You load a face photo, cover a region
(an eye, the nose, the mouth, or anything you paint with a brush), and the model
fills the hidden pixels using what it learned about faces. A slider lets you
compare the original with the restored image.

The model is a U-Net built from **partial convolutions** (convolutions that only
look at the pixels that are still visible) with a **self-attention** layer in the
middle, so it can use the visible parts of a face to guess the hidden part. It was
trained on the CelebA face dataset.

## Key features

- **One-click region masks.** OpenCV finds the face, then the app offers buttons for
  left eye, right eye, nose, mouth, forehead, cheeks and chin.
- **Freehand brush** with mask/erase modes, adjustable brush size, undo/redo, clear and fill.
- **Before/after slider** on the restored image, and **Export** to save the result.
- **Upload or sample.** Drag and drop your own image, or load one of 26 bundled CelebA samples.
- **Monitoring.** Each route reports response times to Prometheus (`/metrics`).
- **Resumable training.** A checkpoint after every epoch, auto-resume, mixed precision,
  and loss logging to TensorBoard and Weights & Biases, built for free Colab/Kaggle GPUs.

## How it works

```
 Browser (HTML canvas + vanilla JS)
   │  1. upload image ─────────►  POST /add_image    → resize to 256×256, store in MongoDB
   │  2. find the face ────────►  POST /detect_face  → OpenCV Haar cascade → 8 face regions
   │  3. paint or pick a region
   │  4. send the mask ────────►  POST /apply_mask
   │                                   │
   │                                   ▼
   │                  InpaintNet (PyTorch, CPU)
   │                  image × mask ─► 7 partial-conv down blocks
   │                               ─► self-attention (bottleneck)
   │                               ─► 7 partial-conv up blocks (+ skip connections)
   │                  keep the visible pixels, take only the hole from the model
   │  5. restored image ◄─────── PNG (as a data URI)
```

**The model in plain words**

| Part | What it does |
|---|---|
| Partial convolution ([Liu et al., 2018](https://arxiv.org/abs/1804.07723)) | A normal convolution would treat the hole as real (black or white) pixels. A partial convolution skips masked pixels, rescales by how many pixels were visible, and the hole shrinks layer by layer. |
| U-Net, 7 down + 7 up blocks | Shrinks the 256×256 image to a small summary, then rebuilds it. Skip connections carry fine detail across. About 26 million trainable parameters. |
| Self-attention ([Zhang et al., 2018](https://arxiv.org/abs/1805.08318)) | At the smallest resolution, every position can look at every other one, so the model can borrow structure from the visible side of the face (for example, the other eye). |

**Training loss** (`inpaint/inpaint/module.py`) is a weighted sum of five parts:

| Loss | Weight | Why |
|---|---|---|
| L1 on the hole | 6 | The filled pixels should match the real ones. |
| L1 on the visible area | 1 | The rest of the image should stay the same. |
| Perceptual (VGG-16 features) | 0.05 | The fill should *look* right, not just match pixel by pixel. |
| Style (Gram matrices of VGG-16 features) | 120 | Texture such as skin and hair should match. |
| Total variation | 0.1 | Smooths the seam between the fill and its surroundings. |

**Data.** CelebA (202,599 aligned celebrity faces), cropped to 256×256 by
`dataset_prep/preprocess.py`. Training holes are drawn from Google QuickDraw
strokes, so the model learns irregular shapes, not just rectangles.

**Training.** Adam (learning rate 2e-4, divided by 10 at the fine-tune epoch) with
mixed precision. Training started from an existing pre-trained checkpoint and
continued on free Colab and Kaggle T4 GPUs. The weights in this repo
(`inpaint/app/static/models/model.state_dict.pth`) are from epoch 10 of that run.

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| Model | PyTorch, torchvision (VGG-16 for the losses) | Standard for research-style models; VGG features give the perceptual and style losses. |
| Web server | Flask + Gunicorn | A small API with a few routes; Gunicorn runs several workers. |
| Frontend | HTML canvas, vanilla JavaScript, CSS | Painting masks needs direct pixel access; no framework needed. |
| Face detection | OpenCV Haar cascade | Fast on CPU, ships with OpenCV, no extra model to download. |
| Storage | MongoDB | Keeps each uploaded image, mask and result. |
| Monitoring | Prometheus | Response time per route and model run time. |
| Packaging | Docker, Docker Compose | One command starts the app, MongoDB, a Mongo admin UI and Prometheus. |
| Training | Colab / Kaggle (T4 GPU), TensorBoard, Weights & Biases | Free GPUs; cloud logs survive a disconnected session. |
| Evaluation | scikit-image (PSNR, SSIM), lpips (LPIPS) | Standard image-quality metrics; LPIPS tracks what people judge as similar. |
| Testing | pytest, GitHub Actions | 13 tests on CPU for every push and pull request; no GPU or MongoDB needed. |

## Run it locally

Needs Docker with Docker Compose.

```bash
git clone https://github.com/PramodIRL/FaceRestore.git
cd FaceRestore/inpaint
docker compose up --build
```

| Service | URL | Purpose |
|---|---|---|
| App | http://localhost:8003 | FaceRestore web app |
| Mongo admin | http://localhost:8004 | Browse stored images and masks |
| Prometheus | http://localhost:9090 | Metrics |

Then click **Sample** (or **Upload**), pick a region under **Face regions** or paint
with the brush, and drag the slider on the right to compare.

> **Which weights does Docker use?** The `Dockerfile` downloads a pre-trained model
> from a Dropbox link into `static/models/model.state_dict`. The fine-tuned weights in
> this repo are saved as `model.state_dict.pth`. To use them, copy that file to
> `inpaint/app/static/models/model.state_dict` before building. Either file works:
> the loader spots the older model (it has no self-attention weights) and runs it
> the way it was trained.

### API

| Method | Route | What it does |
|---|---|---|
| GET | `/` | The web app |
| GET | `/pick_random` | A random sample image |
| POST | `/add_image` | Upload an image (resized to 256×256); returns `image_id` |
| POST | `/detect_face` | The face box and its 8 region boxes |
| POST | `/apply_mask` | Run the model on the stored image with this mask; returns the result and mask coverage |
| GET | `/metrics` | Prometheus metrics |

### Run the tests

```bash
cd inpaint
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q tests
```

They cover the partial convolution (it ignores hidden pixels and shrinks the hole),
checkpoint loading, the QuickDraw mask generator, face regions and the Flask routes
(with an in-memory store instead of MongoDB).

## Train it yourself

1. Download CelebA from [Kaggle](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset)
   into `dataset_prep/archive/`, then crop it:
   ```bash
   cd dataset_prep
   pip install Pillow tqdm
   python preprocess.py        # writes celeba_256.zip
   ```
2. Train on a free GPU with a notebook from `dataset_prep/`:
   `FaceRestore_Training.ipynb` (Colab) or `FaceRestore_Training_Kaggle_Final.ipynb` (Kaggle).
   Both resume from the last checkpoint if the session drops.
3. Copy the checkpoint you want to `inpaint/app/static/models/model.state_dict` and restart the app.

Step-by-step guides: [training_guide.md](training_guide.md) (Colab) and
[training_guide_kaggle.md](training_guide_kaggle.md) (Kaggle).

## Results

`inpaint/evaluate.py` hides parts of each face with QuickDraw strokes (fixed seeds, so
every model gets the same holes), fills them, and scores the whole image. Run on the
26 bundled sample faces with 4 masks each (104 cases; holes cover 13% of the image on
average):

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| Fill the hole with the average colour (no learning) | 21.75 | 0.848 | 0.192 |
| Original pre-trained model (no attention) | 32.84 | **0.947** | **0.031** |
| **This project's fine-tuned model** (with self-attention) | **33.13** | 0.945 | 0.032 |

**What this shows:** both models are far better than the no-learning baseline, and
after about 10 epochs the fine-tuned model with self-attention **roughly matches** the
original. It is 0.3 dB better on PSNR and level on SSIM and LPIPS. It does not clearly
beat it yet. The test set is small, and these CelebA-HQ samples may overlap the
images the models were trained on, so treat the numbers as a sanity check rather
than a benchmark.

```bash
cd inpaint
python evaluate.py --images app/static/random_images --masks-dir <folder with face.ndjson> \
    --checkpoint finetuned=app/static/models/model.state_dict.pth \
    --checkpoint pretrained=<path to the Dropbox model>
```

QuickDraw strokes: [face.ndjson](https://storage.googleapis.com/quickdraw_dataset/full/simplified/face.ndjson)
(the same file the training notebooks use).

Visually, small regions such as the mouth (top screenshot) fill in plausibly. Larger
masks over detailed features such as the eyes come out blurry:

![Eyes and nose masked together: the fill around the eyes is blurry](docs/screenshots/restore-eyes-nose.png)

## Limitations and what's next

| Limitation | What's next |
|---|---|
| The evaluation uses 26 sample faces that may overlap the training data. | Score CelebA's official test split (about 20,000 faces) with `evaluate.py`. |
| After about 10 epochs, fine-tuning with self-attention only matches the original model, and large masks over the eyes are blurry. | Train longer, then try an adversarial (GAN) loss for sharper detail. |
| 256×256 only, on CPU in the app. | GPU inference, or a higher-resolution model. |
| The Haar cascade misses some faces (side views, sunglasses), and region boxes are fixed proportions of the face box. | Use a landmark detector (for example MediaPipe) to place region masks precisely. |
| The app needs MongoDB, so `python app.py` alone does not run; the Flask secret key is hard-coded. | Make storage optional and read secrets from environment variables. |

## Project structure

```
FaceRestore/
├── inpaint/                     # The application
│   ├── app/
│   │   ├── app.py               # Flask routes
│   │   ├── face_detect.py       # OpenCV face and region boxes
│   │   ├── data.py              # MongoDB storage
│   │   ├── metrics.py           # Prometheus metrics
│   │   ├── static/              # main.js, style.css, model weights, sample images
│   │   └── templates/index.html
│   ├── inpaint/
│   │   ├── module.py            # Partial-conv U-Net, self-attention, losses
│   │   ├── inpainter.py         # Loads the weights, runs inference
│   │   └── data.py              # Data loader and QuickDraw mask generator
│   ├── tests/                   # pytest: model, loader, masks, Flask routes
│   ├── evaluate.py              # PSNR / SSIM / LPIPS scores
│   ├── train.py
│   ├── Dockerfile
│   └── docker-compose.yml
├── .github/workflows/ci.yml     # Runs the tests on every push and PR
├── dataset_prep/                # CelebA preprocessing, Colab/Kaggle notebooks
├── training_guide.md
└── training_guide_kaggle.md
```
