# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 11:38:23 2025

@author: sletizia
"""

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.transforms import Affine2D

# Load your image
img = mpimg.imread("./figures/airfoil.png")

fig, ax = plt.subplots()

# Get image dimensions (in pixels)
ny, nx = img.shape[:2]

# Display image in data coordinates (1 unit = 1 pixel)
im = ax.imshow(img, extent=(0, nx, 0, ny))

# Define rotation around image center
rotation_deg = 90
cx, cy = nx / 2, ny / 2

# Apply transform in data coordinates
trans_data = Affine2D().rotate_deg_around(50, 150, rotation_deg) + ax.transData
im.set_transform(trans_data)

# Preserve aspect ratio and image bounds
ax.set_xlim(-1000, 1000)
ax.set_ylim(-1000, 1000)
ax.set_aspect('equal')   # ✅ Keeps the original aspect ratio
# ax.axis('off')           # optional: hide axes

plt.show()
