from PIL import Image
import numpy as np

img = Image.open("avatar_30_zoomed.png").convert("RGBA")
arr = np.array(img)

r,g,b,a = arr[...,0], arr[...,1], arr[...,2], arr[...,3]

# "거의 회색"이면 배경으로 간주 (필요하면 범위 조절)
gray = (np.abs(r-g) < 8) & (np.abs(g-b) < 8) & (a > 0)

arr[gray, 3] = 0  # 투명화

Image.fromarray(arr, "RGBA").save("avatar_clean.png")
print("saved: avatar_clean.png")
