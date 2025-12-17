# import os
# import random
# import numpy as np
# import torch

# from .model import DQN
# from .features import state_to_channels

# # 스승님(Rule Based Agent) 모셔오기
# try:
#     from . import expert as teacher
#     # import agent_code.rule_based_agent.callbacks as teacher
# except ImportError:
#     teacher = None
#     print("Warning: Rule-based agent not found. Teacher forcing disabled.")

# ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'BOMB', 'WAIT']

# def setup(self):
#     self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     self.model = DQN(17, 17, len(ACTIONS)).to(self.device)
    
#     if not self.train and os.path.isfile("my_model.pt"):
#         self.logger.info("Loading model from saved state.")
#         self.model.load_state_dict(torch.load("my_model.pt", map_location=self.device))
#     else:
#         self.logger.info("Setting up model from scratch.")
    
#     self.model.eval()
    
#     # 스승님 초기화
#     if teacher:
#         teacher.setup(self)

# def act(self, game_state: dict) -> str:
#     chosen_action = 'WAIT'
    
#     # 1. 탐험 (Exploration) + Teacher Forcing
#     if self.train and random.random() < self.epsilon:
#         # 위험 감지: 내 주변 4칸 안에 폭탄이 있으면 스승님 말 듣기 (랜덤 X)
#         danger_nearby = check_danger(game_state)
        
#         if danger_nearby and teacher:
#             self.logger.debug("Danger! Consulting Teacher...")
#             chosen_action = teacher.act(self, game_state)
#         elif teacher and random.random() < 0.6: # 안전해도 60%는 스승 따라하기
#             chosen_action = teacher.act(self, game_state)
#         else:
#             self.logger.debug("Acting Randomly...")
#             chosen_action = np.random.choice(ACTIONS)
            
#     # 2. 모델 활용 (Exploitation)
#     else:
#         self.logger.debug("Querying model...")
#         features = state_to_channels(game_state)
#         state = torch.tensor(features).float().unsqueeze(0).to(self.device)
#         with torch.no_grad():
#             q_values = self.model(state)
#             action_idx = q_values.max(1)[1].item()
#         chosen_action = ACTIONS[action_idx]

#     # 3. ★ 최종 안전 필터 (자살 방지)
#     # 결정된 행동이 나를 죽이는 행동이라면 강제로 막습니다.
#     if not is_safe(game_state, chosen_action):
#         self.logger.info(f"BLOCKED SUICIDE ACTION: {chosen_action}")
#         # 대체 행동 찾기: 가능한 행동 중 안전한 것 아무거나 선택
#         for alt_action in ACTIONS:
#             if is_safe(game_state, alt_action):
#                 chosen_action = alt_action
#                 break
                
#     return chosen_action

# def check_danger(game_state):
#     """내 주변 4칸 반경에 폭탄이 있는지 확인"""
#     x, y = game_state['self'][3]
#     for (bx, by), t in game_state['bombs']:
#         if abs(bx - x) + abs(by - y) <= 4:
#             return True
#     return False

# def is_safe(game_state, action):
#     """선택한 행동을 했을 때 다음 턴에 죽는지 확인"""
#     x, y = game_state['self'][3]
    
#     dx, dy = 0, 0
#     if action == 'UP': dy = -1
#     elif action == 'DOWN': dy = 1
#     elif action == 'LEFT': dx = -1
#     elif action == 'RIGHT': dx = 1
#     elif action == 'BOMB': pass # 폭탄 놓는 건 당장은 안전 (다음 턴 문제)
#     elif action == 'WAIT': pass
    
#     nx, ny = x + dx, y + dy
    
#     # 맵 밖/벽/상자 체크
#     if not (0 <= nx < 17 and 0 <= ny < 17): return False
#     if game_state['field'][nx, ny] != 0: return False
    
#     # 이미 폭발 중인 곳
#     if game_state['explosion_map'][nx, ny] > 0: return False
    
#     # 곧(타이머 0) 터질 폭탄 범위 체크
#     for (bx, by), t in game_state['bombs']:
#         if t <= 0:
#             # 십자 범위 (거리 3 이하)
#             if nx == bx and abs(ny - by) <= 3: return False
#             if ny == by and abs(nx - bx) <= 3: return False
            
#     return True

import os
import random
import numpy as np
import torch
from collections import deque

from .model import DQN
from .features import state_to_channels

# 스승님(Rule Based Agent) 모셔오기
try:
    from . import expert as teacher
except ImportError:
    teacher = None
    print("Warning: Rule-based agent not found. Teacher forcing disabled.")

ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'BOMB', 'WAIT']

def setup(self):
    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self.model = DQN(17, 17, len(ACTIONS)).to(self.device)
    
    if not self.train and os.path.isfile("my_model.pt"):
        self.logger.info("Loading model from saved state.")
        self.model.load_state_dict(torch.load("my_model.pt", map_location=self.device))
    else:
        self.logger.info("Setting up model from scratch.")
    
    self.model.eval()
    
    if teacher:
        teacher.setup(self)

def act(self, game_state: dict) -> str:
    # --------------------------------------------------------------
    # [수정됨] 팀킬 방지 및 '마지막 생존자 결정' 로직
    # --------------------------------------------------------------
    my_name = game_state['self'][0]
    
    # 1. 적(다른 이름)과 아군(같은 이름) 분류
    real_enemies = [o for o in game_state['others'] if o[0] != my_name]
    team_mates = [o for o in game_state['others'] if o[0] == my_name]

    # 2. 외부 적이 전멸했고, 팀원이 남아있는 경우 (팀 내전 상황)
    if not real_enemies and team_mates:
        # 나와 팀원들을 모두 합쳐서 좌표(x, y) 순서로 정렬하여 순번을 정함
        # 이렇게 하면 두 에이전트가 서로 누가 1번이고 2번인지 똑같이 인식함
        all_team = [game_state['self']] + team_mates
        # 정렬 기준: (x, y) 좌표
        all_team.sort(key=lambda x: (x[3][0], x[3][1]))
        
        agent_1 = all_team[0] # 1번째 에이전트 (공격자)
        
        # 내가 1번째(공격자)인가?
        if game_state['self'] == agent_1:
            self.logger.info("I am Agent 1. Eliminating teammate.")
            # 팀원을 '진짜 적' 리스트에 추가 -> 이러면 스승/모델이 적으로 인식함
            real_enemies.extend(team_mates)
        
        # 내가 2번째(희생양)인가?
        else:
            self.logger.info("I am Agent 2. Waiting for death.")
            return 'WAIT' # 즉시 대기 (자살 방지 로직도 무시하고 멈춤)

    # 3. game_state 덮어쓰기
    # Agent 1일 경우: real_enemies에 팀원이 포함되어 공격함
    # 평소의 경우: real_enemies에 팀원이 빠져서 공격 안 함
    game_state['others'] = real_enemies
    # --------------------------------------------------------------

    chosen_action = 'WAIT'
    
    # 1. 탐험 (Exploration) + Teacher Forcing
    if self.train and random.random() < self.epsilon:
        danger_nearby = check_danger(game_state)
        
        if danger_nearby and teacher:
            self.logger.debug("Danger! Consulting Teacher...")
            chosen_action = teacher.act(self, game_state)
        elif teacher and random.random() < 0.6:
            chosen_action = teacher.act(self, game_state)
        else:
            self.logger.debug("Acting Randomly...")
            chosen_action = np.random.choice(ACTIONS)
            
    # 2. 모델 활용 (Exploitation)
    else:
        self.logger.debug("Querying model...")
        features = state_to_channels(game_state)
        state = torch.tensor(features).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.model(state)
            action_idx = q_values.max(1)[1].item()
        chosen_action = ACTIONS[action_idx]

    # 3. ★ 최종 안전 필터 (자살 방지)
    if not is_safe(game_state, chosen_action):
        self.logger.info(f"BLOCKED SUICIDE ACTION: {chosen_action}")
        for alt_action in ACTIONS:
            if is_safe(game_state, alt_action):
                chosen_action = alt_action
                break
                
    return chosen_action

def check_danger(game_state):
    x, y = game_state['self'][3]
    for (bx, by), t in game_state['bombs']:
        if abs(bx - x) + abs(by - y) <= 4:
            return True
    return False

def is_safe(game_state, action):
    x, y = game_state['self'][3]
    
    dx, dy = 0, 0
    if action == 'UP': dy = -1
    elif action == 'DOWN': dy = 1
    elif action == 'LEFT': dx = -1
    elif action == 'RIGHT': dx = 1
    elif action == 'BOMB': pass 
    elif action == 'WAIT': pass
    
    nx, ny = x + dx, y + dy
    
    if not (0 <= nx < 17 and 0 <= ny < 17): return False
    if game_state['field'][nx, ny] != 0: return False
    if game_state['explosion_map'][nx, ny] > 0: return False
        
    # # ★ 미래 위험 체크: danger map(폭발/폭탄 예정 범위)
    # channels = state_to_channels(game_state)  # (6,17,17)
    # danger = channels[2, nx, ny]
    # if danger > 0.0:
    #     return False

    # # ★ 폭탄은 "탈출 가능"할 때만 허용 (자폭 방지 핵심)
    # if action == 'BOMB':
    #     if not _can_escape_after_bomb(game_state, max_steps=3):
    #         return False
    for (bx, by), t in game_state['bombs']:
        if t <= 0:
            if nx == bx and abs(ny - by) <= 3: return False
            if ny == by and abs(nx - bx) <= 3: return False
            
    return True

# def _can_escape_after_bomb(game_state, max_steps=3):
#     """
#     현재 위치에 폭탄을 둔다고 가정했을 때,
#     (간단 근사로) max_steps 안에 danger==0인 안전 칸에 도달 가능하면 True.
#     - 폭탄 파워/체인반응/적 방해 등을 완벽히 모델링하진 않지만,
#       '폭탄 놓고 바로 막혀서 죽는' 케이스를 크게 줄여줌.
#     """
#     x, y = game_state['self'][3]

#     # 1) "가상 폭탄" 추가: 내 자리, 타이머=3(기본 봄버맨 설정과 유사)
#     virtual = dict(game_state)
#     virtual_bombs = list(game_state.get('bombs', []))
#     virtual_bombs.append(((x, y), 3))
#     virtual['bombs'] = virtual_bombs

#     # 2) 이 가상 상태에서 danger map 생성
#     ch = state_to_channels(virtual)
#     danger_map = ch[2]  # (17,17)

#     field = game_state['field']
#     explosion_map = game_state['explosion_map']

#     def passable(px, py):
#         if not (0 <= px < 17 and 0 <= py < 17):
#             return False
#         if field[px, py] != 0:
#             return False
#         if explosion_map[px, py] > 0:
#             return False
#         return True

#     # 3) BFS (시간축을 엄밀히 다루진 않고, "짧은 시간 내 안전 칸 존재"를 보는 근사)
#     q = deque()
#     q.append((x, y, 0))
#     visited = set([(x, y, 0)])

#     # 시작 칸이 이미 위험(폭탄 놓자마자 자기자리 위험)이어도,
#     # max_steps 내에 안전칸 도달 가능하면 OK로 본다.
#     while q:
#         cx, cy, d = q.popleft()

#         # 도달한 위치가 안전하면 성공
#         if danger_map[cx, cy] == 0.0:
#             return True

#         if d >= max_steps:
#             continue

#         for dx, dy in [(0,0), (1,0), (-1,0), (0,1), (0,-1)]:  # WAIT 포함
#             nx, ny = cx + dx, cy + dy
#             nd = d + 1
#             if not passable(nx, ny):
#                 continue
#             key = (nx, ny, nd)
#             if key in visited:
#                 continue
#             visited.add(key)
#             q.append((nx, ny, nd))

#     return False