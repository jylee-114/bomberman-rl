from PIL import Image

img = Image.open("moohani_final.png")
print(img.size)   # (width, height)

import numpy as np

arr = np.array(Image.open("moohani_final.png").convert("RGBA"))
print(arr.shape)
