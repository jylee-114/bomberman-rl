import numpy as np
from PIL import Image

IN_PATH  = "moohani_final.png"
OUT_PATH = "moohani_32_hybrid.png"

img = Image.open(IN_PATH).convert("RGBA")
arr = np.array(img).astype(np.float32)

H, W, _ = arr.shape
block = 64
outH, outW = H // block, W // block

out = np.zeros((outH, outW, 4), dtype=np.float32)

VAR_THRESHOLD = 500.0  # 🔧 조절 포인트 (중요)

for oy in range(outH):
    for ox in range(outW):
        block_px = arr[
            oy*block:(oy+1)*block,
            ox*block:(ox+1)*block,
            :
        ]  # (64,64,4)

        rgb = block_px[..., :3]
        var = rgb.var()

        if var < VAR_THRESHOLD:
            # 내부 → 평균
            out[oy, ox] = block_px.mean(axis=(0,1))
        else:
            # 경계 → 대표 픽셀 (중앙 픽셀)
            out[oy, ox] = block_px[block//2, block//2]

out = np.round(out).clip(0,255).astype(np.uint8)
Image.fromarray(out, "RGBA").save(OUT_PATH)
print("saved:", OUT_PATH)
