from PIL import Image
import numpy as np

IN_PATH  = "avatar_20_cropped.png"
OUT_PATH = "avatar_20_eyes.png"

img = Image.open(IN_PATH).convert("RGBA")
arr = np.array(img)

H, W, _ = arr.shape
assert (H, W) == (20, 20), f"이미지 크기가 20x20이 아님: {(W, H)}"

# (x, y) 좌표들만 검정으로 설정
targets = [(6, 7), (7, 7), (12, 7), (13, 7)]

for x, y in targets:
    arr[y, x] = [0, 0, 0, 255]  # RGBA: 검정, 불투명

out = Image.fromarray(arr, "RGBA")
out.save(OUT_PATH)

print("saved:", OUT_PATH)
