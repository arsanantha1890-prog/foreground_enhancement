# Stage 2 — Supervised Foreground Enhancement (SUIM)

Second stage of the underwater object-detection pipeline. Takes the
Stage-1-enhanced image and produces a **foreground-enhanced** output
where the primary subject (fish, coral, divers, wrecks, robots) is
amplified and the background (water, sand, plants, rocks) is suppressed.
Trained on **SUIM** segmentation masks.

```
Original Underwater Image
        │
        ▼
Stage 1 Adaptive Enhancement Filter        (classical CV, already built)
        │
        ▼
Stage 1 Enhanced Image
        │
        ▼
Stage 2 Attention U-Net                    (this project)
        │
        ▼
Attention Map (alpha) + Foreground-Enhanced Image
        │
        ▼
Stage 3 YOLO Detector                      (future)
```

---

## Why segmentation masks are used only during training

Masks are the **supervision signal** — the target the network's raw
prediction is compared against during gradient descent. The optimizer
adjusts the network's weights so predictions on training images match
those targets. Once training ends, those weights *are* the learned rule
for "what is foreground". The masks have done their job.

## Why masks are not required during testing

The trained weights encode the learned mapping from image to attention
map. There is no external inference-time input needed — this is standard
supervised learning. Exactly the same reason an ImageNet classifier
does not need class labels at inference.

## How the network learns to predict foreground at inference without masks

During training the network sees thousands of (image, mask) pairs. It
internalises the visual patterns that statistically correlate with
foreground — fish silhouettes, coral textures, diver body parts, motion
contours — and stores these patterns in its convolutional weights. At
test time, the same filters activate on the same visual patterns in
unseen images and produce a plausible attention map.

---

## Architecture — Attention U-Net (Oktay et al., 2018)

We chose Attention U-Net after comparing candidates:

| Architecture | Fit for foreground enhancement | Reason |
|---|---|---|
| Plain U-Net | Adequate | Skips preserve boundaries; no explicit suppression mechanism |
| Residual U-Net | Adequate | Deeper features; still no attention |
| DeepLabV3+ | Overkill | Designed for many-class segmentation; heavier than we need |
| HRNet | Overkill | Even heavier; multi-resolution architecture is not needed for a single binary output |
| FPN | Poor | Designed for detection heads |
| Lightweight encoder-decoder | Poor | Loses fine detail without skip connections |
| **Attention U-Net** | **Best** | Attention gates explicitly learn *what to suppress* — matches the task |

At every skip connection between encoder and decoder, an **attention
gate** looks at the shallower high-resolution feature `x` and a gating
signal `g` from the deeper (more semantic) decoder feature. It computes
a spatial attention coefficient `alpha in (0, 1)` and passes `x * alpha`
into the decoder. Regions the deeper feature considers unimportant get
gated toward zero.

Why this is the right architecture here:

* **Suppresses background better than a plain CNN**: gates explicitly
  attenuate irrelevant features rather than just failing to reinforce them.
* **Preserves object boundaries**: skip connections carry crisp
  high-resolution features from the encoder; gates only re-weight, they
  never spatially blur.
* **Integrates cleanly with Stage 1**: BGR uint8 in, BGR uint8 out at
  the same resolution.
* **Lightweight**: ~7.85 M parameters at `base_channels=32`.
* **Interpretable**: attention coefficients are visualisable and are
  saved by `test.py`.

## Loss function

Combined loss with three complementary terms:

* **BCE (logits)** — well-calibrated per-pixel binary classification;
  the workhorse for supervised segmentation.
* **Dice** — measures `2 * |P n T| / (|P| + |T|)`, robust to fg/bg
  pixel imbalance (fg is typically 10-30% of pixels in underwater scenes).
* **Sobel edge loss** — L1 between gradient magnitudes of prediction
  and target; forces sharp boundaries in the predicted alpha, critical
  because the alpha will be multiplied with the input image (soft edges
  produce visible haloes in the output).

```
L = 1.0 * BCE + 1.0 * Dice + 0.5 * SobelEdgeL1
```

## Why predict an attention map first, then enhance

Instead of regressing the enhanced image directly, we predict a single-
channel attention map `alpha in [0, 1]` and compose the final output
as `output = input * (fg_gain * alpha + bg_suppress * (1 - alpha))`.
Four advantages:

1. **Interpretability**: `alpha` is a heatmap you can look at. If a
   fish is missed, you can see it in the map. Direct image regression
   is a black box.
2. **Compositional guarantee**: the final image is a deterministic
   function of `(input, alpha)`. This mathematically guarantees no
   colour drift, no hallucinated content, no visual artifacts. The
   network only decides *where*, not *how*.
3. **Sample efficiency**: single-channel mask regression is a much
   easier learning problem than image-to-image regression. Image
   regression typically needs adversarial or perceptual losses.
4. **Runtime tunability**: `fg_gain` and `bg_suppress` are inference-
   time constants. You can adjust enhancement strength without
   retraining. Direct image regression bakes strength into weights.

---

## Folder structure

```
foreground_enhancement/
├── train.py            # training script (AMP + resumable)
├── test.py             # inference CLI (also exposes full_pipeline())
├── model.py            # Attention U-Net
├── dataset.py          # SUIM loader with Stage 1 caching
├── losses.py           # BCE + Dice + Sobel edge combined
├── utils.py            # Stage 1 import isolation, tensor & mask helpers
├── config.py           # all hyperparameters and paths
├── requirements.txt
├── README.md
├── checkpoints/        # populated at run time
└── outputs/            # populated at run time
```

---

## Dataset structure

The trainer expects the standard SUIM release layout:

```
data/SUIM/
├── train_val/
│   ├── images/         RGB images (JPG/PNG)
│   └── masks/          RGB masks with SUIM's 8-class palette
└── TEST/
    ├── images/
    └── masks/
```

If your local SUIM lives elsewhere, edit these paths in `config.py`:

```python
TRAIN_IMAGE_DIR = SUIM_ROOT / "train_val" / "images"
TRAIN_MASK_DIR  = SUIM_ROOT / "train_val" / "masks"
VAL_IMAGE_DIR   = SUIM_ROOT / "TEST"      / "images"
VAL_MASK_DIR    = SUIM_ROOT / "TEST"      / "masks"
```

### SUIM class palette (canonical colours, RGB)

| Code | Class | RGB |
|------|-------|-----|
| BW | background waterbody | (0, 0, 0) |
| HD | human divers | (0, 0, 255) |
| PF | aquatic plants and flora | (0, 255, 0) |
| WR | wrecks and ruins | (0, 255, 255) |
| RO | robots and instruments | (255, 0, 0) |
| RI | reefs and invertebrates | (255, 0, 255) |
| FV | fish and vertebrates | (255, 255, 0) |
| SR | sand, sea-floor, rocks | (255, 255, 255) |

By default, `config.FOREGROUND_CLASSES = ("HD", "WR", "RO", "RI", "FV")` —
plants, sand, water, sky are treated as background. Adjust to taste.

---

## Installation

```bash
pip install -r requirements.txt
```

CUDA is used automatically if available. Mixed precision guards itself
off on CPU.

If you're on a network-restricted machine, silence the albumentations
version-check warnings once:

```bash
# Windows (permanent for user account)
setx NO_ALBUMENTATIONS_UPDATE 1

# Linux/macOS (session-local)
export NO_ALBUMENTATIONS_UPDATE=1
```

`train.py` and `test.py` set this environment variable defensively at
startup so most users won't need to.

---

## Training pipeline

At each `__getitem__` in dataset.py:

1. Read the raw SUIM image from `TRAIN_IMAGE_DIR`.
2. Apply Stage 1 (via `utils.load_stage1`) to get a Stage-1-enhanced image.
   *This result is cached to `STAGE1_CACHE_DIR/` as PNG so epoch 2+ is fast.*
3. Read the corresponding SUIM RGB mask, decode to a binary foreground
   mask using `config.FOREGROUND_CLASSES`.
4. Apply albumentations transforms (resize, flip, colour/affine jitter)
   to the pair.
5. Return `(tensor image, tensor mask)`.

At each training step:

```
image tensor
    │
    ▼
AttentionUNet
    │
    ▼
logits  →  sigmoid  →  alpha (predicted)
    │
    ▼
CombinedLoss(logits, mask)   ← ground-truth SUIM binary mask
    │
    ▼
backward + AdamW step
```

Kicked off with:

```bash
python train.py
```

Key CLI flags:

| Flag | Default | Purpose |
|---|---|---|
| `--epochs N` | 60 | training epochs |
| `--batch-size N` | 16 | batch size |
| `--lr X` | 1e-4 | initial learning rate (cosine schedule) |
| `--workers N` | 4 | DataLoader workers |
| `--resume PATH` | — | resume from a checkpoint |
| `--no-amp` | off | disable mixed precision |
| `--seed N` | 42 | RNG seed |

Console output per epoch:

```
[epoch  12/60] train_loss=0.2103 (bce=0.083 dice=0.096 edge=0.062)
              val_loss=0.2287  val_iou=0.7621  time=54.3s
  new best (val_loss=0.2287) -> best.pt
```

Files written during / after training:

| File | Contents |
|---|---|
| `checkpoints/latest.pt` | full state after every epoch (resumable) |
| `checkpoints/best.pt` | checkpoint with the lowest val loss |
| `outputs/training_curves.png` | loss + val IoU + LR plots |
| `outputs/history.json` | raw per-epoch metrics |

---

## Testing pipeline

```
raw image (BGR uint8)
    │
    ▼
Stage 1 enhance (from sibling ../underwater_filter)
    │
    ▼
Stage-1-enhanced image
    │
    ▼
AttentionUNet(load best.pt)
    │
    ▼
sigmoid(logits) -> alpha in [0, 1]
    │
    ▼
final = image * (fg_gain * alpha + bg_suppress * (1 - alpha))
    │
    ▼
save all visualisations to outputs/
```

Kicked off with:

```bash
python test.py --image path/to/frame.jpg
```

Useful flags:

| Flag | Purpose |
|---|---|
| `--skip-stage1` | input is already Stage-1-enhanced |
| `--stage1-dir PATH` | Stage 1 is not a sibling directory |
| `--checkpoint PATH` | use a different checkpoint |
| `--fg-gain X` | override `FG_GAIN` (default 1.0) |
| `--bg-suppress X` | override `BG_SUPPRESS` (default 0.30) |
| `--no-display` | headless / skip matplotlib preview |

Outputs saved for input file `frame.jpg`:

| File | Contents |
|---|---|
| `frame_00_original.png` | raw input |
| `frame_01_stage1.png` | after Stage 1 |
| `frame_02_attention.png` | predicted alpha (viridis colourmap) |
| `frame_03_probability.png` | raw sigmoid probability (grayscale) |
| `frame_04_attention_alpha{1,2,3,4}.png` | attention-gate coefficients per decoder depth |
| `frame_05_foreground_enhanced.png` | **the final Stage 2 output** |
| `frame_comparison.png` | 3x2 labelled grid of everything above |

---

## Example commands

```bash
# 1. install
pip install -r requirements.txt

# 2. place SUIM at data/SUIM/  (or edit paths in config.py)

# 3. train
python train.py

# 4. resume if interrupted
python train.py --resume checkpoints/latest.pt

# 5. test on a fresh underwater image
python test.py --image path/to/fish_scene.jpg

# 6. same, but tune enhancement strength without retraining
python test.py --image path/to/fish_scene.jpg --bg-suppress 0.15

# 7. process a directory (custom script)
for f in frames/*.jpg; do
    python test.py --image "$f" --no-display
done
```

---

## Hyperparameters (from config.py)

| Group | Parameter | Default | Notes |
|---|---|---|---|
| Model | `BASE_CHANNELS` | 32 | width of the first encoder stage |
| Model | `IMG_SIZE` | 256 | square training resolution |
| Optim | `LEARNING_RATE` | 1e-4 | AdamW; cosine schedule |
| Optim | `WEIGHT_DECAY` | 1e-5 | |
| Optim | `BATCH_SIZE` | 16 | |
| Optim | `NUM_EPOCHS` | 60 | |
| Optim | `GRAD_CLIP` | 1.0 | global gradient-norm clip |
| Loss  | `LOSS_W_BCE`  | 1.0 | |
| Loss  | `LOSS_W_DICE` | 1.0 | |
| Loss  | `LOSS_W_EDGE` | 0.5 | |
| Enh.  | `FG_GAIN` | 1.0 | foreground multiplier |
| Enh.  | `BG_SUPPRESS` | 0.30 | background multiplier |

---

## Integration with future YOLO (Stage 3)

`test.py` exposes a reusable function:

```python
import cv2
from test import full_pipeline

img = cv2.imread("frame.jpg")               # BGR uint8
enhanced = full_pipeline(img)               # BGR uint8, same resolution
detections = yolo(enhanced)                 # your future module
```

Load once, use many:

```python
import torch, config
from test import load_model, full_pipeline

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model(config.CHECKPOINTS_DIR / "best.pt", device)  # once

for frame in video_stream:
    enhanced = full_pipeline(frame, model=model, device=device)
    detections = yolo(enhanced)
```

The interface contract Stage 3 relies on: **BGR uint8 in -> BGR uint8
out, same H x W x 3 shape as input**. That contract is enforced by
`utils.pad_to_multiple` (pads for the network, crops back to the input's
exact dimensions before returning).

You can also pre-process an entire detection dataset once, then train
YOLO on the enhanced images with the original bounding-box labels
(resolution is preserved so boxes stay valid).

---

## Troubleshooting

**"Stage 1 not found at .../underwater_filter"**
`test.py` and `dataset.py` expect Stage 1 to live in a sibling directory
`../underwater_filter/`. Either put the two projects next to each
other, or pass `--stage1-dir /explicit/path`.

**"no mask found for stem=..."**
Mask filenames must share a stem with the images. `img_001.jpg` needs
`img_001.bmp` (or `.png/.jpg/.jpeg`). SUIM ships with `.bmp` masks.

**CUDA out of memory during training**
Drop `--batch-size` (16 -> 8 -> 4). If still OOM, drop `IMG_SIZE` in
`config.py` (256 -> 192).

**Val loss doesn't decrease**
Almost always means the masks are wrong. Open a few decoded binary
masks from the cache (write with `cv2.imwrite`) and confirm foreground
pixels are white. Also verify `FOREGROUND_CLASSES` in `config.py`
matches your intent.

**Training is slow (Stage 1 running every sample)**
Expected on epoch 1. Make sure `STAGE1_CACHE_DIR` is set (default:
`data/stage1_cache/`) and writable. Epoch 2 onwards reads pre-computed
PNGs and is many times faster.

**AMP deprecation warning**
Your PyTorch is older than 2.4; the code falls back to the legacy API.
Harmless; upgrade to torch >= 2.4 to silence.

---

## References

- Oktay, O. et al. (2018), *Attention U-Net: Learning Where to Look for
  the Pancreas.* MIDL. arXiv:1804.03999.
- Islam, M. J. et al. (2020), *SUIM: Semantic Segmentation of Underwater
  Imagery.* IROS.
- Ronneberger, O., Fischer, P., & Brox, T. (2015), *U-Net: Convolutional
  Networks for Biomedical Image Segmentation.* MICCAI.
- Milletari, F. et al. (2016), *V-Net: Fully Convolutional Neural
  Networks for Volumetric Medical Image Segmentation.* (Dice loss.)
