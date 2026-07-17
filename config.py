"""
config.py
=========
Central configuration for the supervised foreground enhancement network.

Every hyperparameter and path lives here with an explaining comment.
Modify values here; no need to edit train.py, test.py, or dataset.py.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT     = Path(__file__).resolve().parent
CHECKPOINTS_DIR  = PROJECT_ROOT / "checkpoints"
OUTPUTS_DIR      = PROJECT_ROOT / "outputs"

# SUIM dataset root. Point this at your local copy of SUIM. The trainer
# expects this layout (SUIM's official release layout):
#
#   SUIM_ROOT/
#   ├── train_val/
#   │   ├── images/     RGB images
#   │   └── masks/      RGB masks (SUIM 8-class palette)
#   └── TEST/
#       ├── images/
#       └── masks/
#
# If your local structure differs, override the four paths below.
SUIM_ROOT        = PROJECT_ROOT / "data" / "SUIM"
TRAIN_IMAGE_DIR  = SUIM_ROOT / "train_val" / "images"
TRAIN_MASK_DIR   = SUIM_ROOT / "train_val" / "masks"
VAL_IMAGE_DIR    = SUIM_ROOT / "TEST"      / "images"
VAL_MASK_DIR     = SUIM_ROOT / "TEST"      / "masks"

# Stage 1 project (sibling directory by default). test.py accepts a CLI
# override if your layout is different.
STAGE1_DIR       = PROJECT_ROOT.parent / "underwater_filter"

# Optional: cache Stage-1-enhanced images on disk so the second training
# epoch onwards is fast. Set to None to disable caching (Stage 1 will run
# on every sample every epoch, which is slow but always fresh).
STAGE1_CACHE_DIR = PROJECT_ROOT / "data" / "stage1_cache"

# ---------------------------------------------------------------------------
# SUIM class-to-foreground mapping
# ---------------------------------------------------------------------------
# SUIM masks are RGB with one colour per class. The 8 official classes are
# below. See Islam et al., "SUIM: Semantic Segmentation of Underwater
# Imagery" (2020) for the canonical palette.
SUIM_CLASS_COLORS = {
    "BW": (0,   0,   0  ),   # background waterbody
    "HD": (0,   0,   255),   # human divers
    "PF": (0,   255, 0  ),   # aquatic plants and flora
    "WR": (0,   255, 255),   # wrecks and ruins
    "RO": (255, 0,   0  ),   # robots and instruments
    "RI": (255, 0,   255),   # reefs and invertebrates
    "FV": (255, 255, 0  ),   # fish and vertebrates
    "SR": (255, 255, 255),   # sand, sea-floor, rocks
}

# Foreground = classes we want to amplify. Everything else = background.
# Per the project spec: fish, divers, wrecks, robots, invertebrates are
# foreground; water, plants, sand, rocks, sky are background.
FOREGROUND_CLASSES = ("HD", "WR", "RO", "RI", "FV")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
IMG_SIZE       = 256   # square training resolution
IN_CHANNELS    = 3
OUT_CHANNELS   = 1     # single-channel attention (foreground probability)
BASE_CHANNELS  = 32    # base width; ~7M parameters total at this size

# Input to the U-Net must be a multiple of 2^depth = 16 (4 downsamplings).
# test.py pads to this multiple then crops back.
TEST_SIZE_MULTIPLE = 16

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
BATCH_SIZE      = 16
NUM_EPOCHS      = 60
LEARNING_RATE   = 1e-4
WEIGHT_DECAY    = 1e-5
NUM_WORKERS     = 4
SEED            = 42
USE_AMP         = True   # mixed precision (auto-disabled on CPU)
GRAD_CLIP       = 1.0

# ---------------------------------------------------------------------------
# Loss weights (see losses.py for the derivation of each)
# ---------------------------------------------------------------------------
LOSS_W_BCE   = 1.0   # binary cross-entropy on logits
LOSS_W_DICE  = 1.0   # soft Dice on probabilities
LOSS_W_EDGE  = 0.5   # Sobel-gradient L1 (sharp boundary prior)

# ---------------------------------------------------------------------------
# Inference-time foreground enhancement
# ---------------------------------------------------------------------------
# final = stage1_image * (FG_GAIN * alpha + BG_SUPPRESS * (1 - alpha))
# With defaults, foreground stays at Stage-1 brightness and background
# darkens to 30% - a natural spotlight without destroying context.
FG_GAIN      = 1.0
BG_SUPPRESS  = 0.30

# ---------------------------------------------------------------------------
# ImageNet normalisation (used inside the network's preprocessing)
# ---------------------------------------------------------------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
