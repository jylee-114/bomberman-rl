import numpy as np

def state_to_channels(game_state):
    """
    게임 상태를 (6, 17, 17) 텐서로 변환
    채널: 1.벽 2.상자 3.위험지도(폭발+폭탄예정) 4.코인 5.적 6.나
    """
    if game_state is None:
        return None

    field = game_state['field']
    bombs = game_state['bombs']
    explosion_map = game_state['explosion_map']
    coins = game_state['coins']
    others = game_state['others']
    self_info = game_state['self']

    # (Channels, Height, Width)
    channels = np.zeros((6, 17, 17), dtype=np.float32)

    # 1. 돌벽 (Stone Walls)
    channels[0] = (field == 1).astype(np.float32)

    # 2. 상자 (Crates)
    channels[1] = (field == -1).astype(np.float32)

    # 3. 위험 지도 (Danger Map) - 여기가 핵심!
    # 이미 터진 곳 + 곧 터질 폭탄 범위
    channels[2] = (explosion_map > 0).astype(np.float32)
    
    for (bx, by), t in bombs:
        # 타이머가 적을수록(0에 가까울수록) 값은 1.0에 가까워짐 (매우 위험)
        danger_level = 1.0 / (t + 1)
        
        # 폭탄 중심
        channels[2, bx, by] = max(channels[2, bx, by], danger_level)
        
        # 4방향 확산 (BOMB_POWER = 3 가정)
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            for i in range(1, 4):
                nx, ny = bx + dx*i, by + dy*i
                
                # 맵 밖이거나 돌벽이면 확산 중단
                if not (0 <= nx < 17 and 0 <= ny < 17) or field[nx, ny] == 1:
                    break
                
                channels[2, nx, ny] = max(channels[2, nx, ny], danger_level)

    # 4. 코인
    for cx, cy in coins:
        channels[3, cx, cy] = 1.0

    # 5. 적
    for _, _, _, (ox, oy) in others:
        channels[4, ox, oy] = 1.0

    # 6. 나
    _, _, _, (sx, sy) = self_info
    channels[5, sx, sy] = 1.0

    return channels