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

**No numbers yet.** The repo has no evaluation script, so there are no PSNR, SSIM or
LPIPS scores to report; results so far are visual. Small regions such as the mouth
(top screenshot) fill in plausibly. Larger masks over detailed features such as the
eyes come out blurry:

![Eyes and nose masked together: the fill around the eyes is blurry](docs/screenshots/restore-eyes-nose.png)

## Limitations and what's next

| Limitation | What's next |
|---|---|
| No quantitative evaluation. | Add a script that scores a held-out CelebA set with PSNR, SSIM and LPIPS, and report the numbers here. |
| No automated tests or CI. | Add pytest tests for the partial convolution, mask handling and API routes, and run them on GitHub Actions. |
| Large masks over the eyes are blurry; about 10 epochs of fine-tuning so far. | Train longer, and try an adversarial (GAN) loss for sharper detail. |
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
│   ├── train.py
│   ├── Dockerfile
│   └── docker-compose.yml
├── dataset_prep/                # CelebA preprocessing, Colab/Kaggle notebooks
├── training_guide.md
└── training_guide_kaggle.md
```
