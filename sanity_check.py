import cv2
from pathlib import Path
from utils import suim_rgb_to_binary

mask_path = next(Path('data/SUIM/train_val/masks').iterdir())
mask_bgr = cv2.imread(str(mask_path))
mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
binary = suim_rgb_to_binary(mask_rgb)

n_unique = len({tuple(c) for c in mask_rgb.reshape(-1, 3)})
print(f'mask: {mask_path.name}')
print(f'unique colours in mask: {n_unique}')
print(f'foreground pixels: {(binary > 0).mean():.1%}')

Path('outputs').mkdir(exist_ok=True)
cv2.imwrite('outputs/_sanity_mask.png', binary)
print('saved outputs/_sanity_mask.png - open it and confirm foreground is white')