import numpy as np
from PIL import Image

arr = np.array(Image.open("avatar.png").convert("RGBA"))
print("A=0 픽셀 개수:", (arr[...,3] == 0).sum())

# from PIL import Image
# import numpy as np
# from collections import deque

# IN_PATH  = "avatar.png"
# OUT_PATH = "avatar_transparent.png"

# img = Image.open(IN_PATH).convert("RGBA")
# arr = np.array(img).copy()
# h, w, _ = arr.shape

# # 배경 색 샘플 (모서리)
# bg_colors = [
#     arr[0,0][:3],
#     arr[0,w-1][:3],
#     arr[h-1,0][:3],
#     arr[h-1,w-1][:3],
# ]
# bg_colors = [tuple(map(int,c)) for c in bg_colors]

# TOL = 25  # ← 제일 중요한 값 (15~35 조절)

# def is_bg(rgb):
#     r,g,b = map(int, rgb)
#     for cr,cg,cb in bg_colors:
#         if abs(r-cr)<=TOL and abs(g-cg)<=TOL and abs(b-cb)<=TOL:
#             return True
#     return False

# visited = np.zeros((h,w), dtype=bool)
# q = deque()

# # 테두리에서 시작
# for x in range(w):
#     q.append((0,x)); q.append((h-1,x))
# for y in range(h):
#     q.append((y,0)); q.append((y,w-1))

# while q:
#     y,x = q.popleft()
#     if visited[y,x]:
#         continue
#     visited[y,x] = True

#     if is_bg(arr[y,x,:3]):
#         # 핵심: 여기서 A를 0으로 만든다
#         arr[y,x] = [0,0,0,0]
#         for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
#             ny,nx = y+dy, x+dx
#             if 0<=ny<h and 0<=nx<w and not visited[ny,nx]:
#                 q.append((ny,nx))

# Image.fromarray(arr, "RGBA").save(OUT_PATH)
# print("saved:", OUT_PATH)
