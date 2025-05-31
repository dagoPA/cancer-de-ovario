import os

import numpy as np
import openslide
from PIL import Image
from matplotlib import pyplot as plt

Image.MAX_IMAGE_PIXELS = None
path = "/vast/scratch/dp003/UBC-OCEAN/train_images/66.tiff"
name = os.path.splitext(os.path.basename(path))[0]
wsi = openslide.open_slide(path)
level_downsamples = wsi.level_downsamples
level_dim = wsi.level_dimensions

coord = (15000, 15000)
patch_level = 0
patch_size = 512

img = wsi.read_region(coord, patch_level, (patch_size, patch_size)).convert('RGB')
img_array = np.array(img)

plt.imshow(img_array)
plt.axis('off')
plt.show()

print('completed')
