from PIL import Image

img = Image.open("avatar_20_eyes.png").convert("RGBA")
print(img.size)  # (32, 32)

# 상하좌우 4px 제거
#cropped = img.crop((6, 6, 26, 26))
#print(cropped.size)  # (24, 24)

#cropped.save("avatar_20_cropped.png")
resized = img.resize((30, 30), Image.NEAREST)
resized.save("avatar_30_zoomed.png")
