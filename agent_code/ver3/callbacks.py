# import os
# import pickle
# import random
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# try:
#     from . import expert as expert_agent
#     #import agent_code.rule_based_agent.callbacks as expert_agent
# except ImportError:
#     print("WARNING: Rule-based agent not found. Expert guidance will be disabled.")
#     expert_agent = None

# ACTIONS = ['UP', 'RIGHT', 'DOWN', 'LEFT', 'WAIT', 'BOMB']

# class DQN(nn.Module):
#     """
#     CNN 기반의 Deep Q-Network
#     입력: (Batch, 6, 17, 17)
#     출력: (Batch, 6)
#     """
#     def __init__(self, input_channels=6, num_actions=6):
#         super(DQN, self).__init__()
#         # 특징 추출 (CNN)
#         self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
#         self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
#         self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        
#         # 행동 결정 (FC)
#         self.fc1 = nn.Linear(64 * 17 * 17, 512)
#         self.fc2 = nn.Linear(512, num_actions)

#     def forward(self, x):
#         x = F.relu(self.conv1(x))
#         x = F.relu(self.conv2(x))
#         x = F.relu(self.conv3(x))
#         x = x.view(x.size(0), -1)  # Flatten
#         x = F.relu(self.fc1(x))
#         return self.fc2(x)

# def setup(self):
#     """에이전트 초기화: 모델 로드 및 스승 설정"""
#     self.logger.info("Setting up agent...")
    
#     # 스승 에이전트 초기화
#     if expert_agent and hasattr(expert_agent, 'setup'):
#         expert_agent.setup(self)

#     # 모델 준비 (CPU/GPU 자동 설정)
#     self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     self.logger.info(f"Using device: {self.device}")

#     if self.train or not os.path.isfile("my-saved-model.pt"):
#         self.logger.info("Creating new model from scratch.")
#         self.model = DQN().to(self.device)
#     else:
#         self.logger.info("Loading saved model.")
#         with open("my-saved-model.pt", "rb") as file:
#             self.model = torch.load(file, map_location=self.device)
    
#     self.model.eval() # 추론 모드

# def act(self, game_state: dict) -> str:
#     """
#     행동 결정 함수
#     1. 스승의 조언 (학습 초기)
#     2. 모델 추론 (학습 후반 및 실전)
#     3. 안전 장치 (자살 방지)
#     """
#     chosen_action = 'WAIT'
    
#     # 1. 상태 전처리
#     features = state_to_features(game_state)
#     features_tensor = torch.from_numpy(features).float().unsqueeze(0).to(self.device)

#     # 2. 행동 선택 (Exploration vs Exploitation)
#     # self.epsilon은 train.py에서 관리됩니다.
#     if self.train and random.random() < self.epsilon:
#         # === [Guided Exploration] 스승에게 물어보기 ===
#         self.logger.debug("Asking TEACHER for advice...")
#         if expert_agent:
#             try:
#                 chosen_action = expert_agent.act(self, game_state)
#                 if chosen_action is None: 
#                     chosen_action = np.random.choice(ACTIONS)
#             except Exception:
#                 chosen_action = np.random.choice(ACTIONS)
#         else:
#             chosen_action = np.random.choice(ACTIONS)
#     else:
#         # === [Model Inference] DQN 모델 사용 ===
#         self.logger.debug("Querying DQN model...")
#         with torch.no_grad():
#             q_values = self.model(features_tensor)
#             action_idx = torch.argmax(q_values).item()
#             chosen_action = ACTIONS[action_idx]

#     # 3. === [Safety Shield] 자살 방지 필터 ===
#     # 선택된 행동이 즉사를 유발한다면 'WAIT'으로 변경 (혹은 다른 안전한 행동 탐색)
#     if is_suicide(chosen_action, game_state):
#         self.logger.info(f"Safety Shield Triggered! Blocked: {chosen_action}")
#         chosen_action = 'WAIT' 
#         # 만약 WAIT도 자살(폭탄 위)이라면 어쩔 수 없지만, 불 속으로 뛰어드는 건 막습니다.

#     return chosen_action

# def is_suicide(action, game_state):
#     """
#     선택한 행동을 했을 때, 이동하려는 칸이 '지금 당장' 위험 지역(폭발)인지 확인
#     """
#     if action == 'WAIT' or action == 'BOMB':
#         return False # 제자리 대기나 폭탄 설치가 당장 죽는 건 아님 (심화 로직 필요)

#     x, y = game_state['self'][3]
#     explosion_map = game_state['explosion_map']
    
#     # 이동 좌표 계산
#     dx, dy = 0, 0
#     if action == 'UP': dy = -1
#     elif action == 'DOWN': dy = 1
#     elif action == 'LEFT': dx = -1
#     elif action == 'RIGHT': dx = 1
    
#     nx, ny = x + dx, y + dy
    
#     # 맵 밖 체크
#     if not (0 <= nx < 17 and 0 <= ny < 17):
#         return True
    
#     # 폭발 맵 체크 (값이 0보다 크면 위험)
#     if explosion_map[nx, ny] > 0:
#         return True
        
#     return False

# def state_to_features(game_state: dict) -> np.array:
#     """
#     Game State -> (6, 17, 17) Tensor
#     Channels: [Walls, Crates, Danger, Coins, Me, Others]
#     """
#     if game_state is None:
#         return None

#     field = game_state['field']
#     self_info = game_state['self']
#     others = game_state['others']
#     bombs = game_state['bombs']
#     coins = game_state['coins']
#     explosion_map = game_state['explosion_map']

#     channels = []
    
#     # 1. Walls
#     channels.append((field == 1).astype(int))
#     # 2. Crates
#     channels.append((field == -1).astype(int))
#     # 3. Danger (Bombs + Explosions)
#     danger_map = np.zeros_like(field)
#     for (x, y), t in bombs:
#         danger_map[x, y] = 5 - t # 타이머가 작을수록 값 큼
#     danger_map += (explosion_map > 0).astype(int)
#     channels.append(danger_map)
#     # 4. Coins
#     coin_map = np.zeros_like(field)
#     for (x, y) in coins:
#         coin_map[x, y] = 1
#     channels.append(coin_map)
#     # 5. Me
#     me_map = np.zeros_like(field)
#     try:
#         me_map[self_info[3]] = 1
#     except: pass
#     channels.append(me_map)
#     # 6. Others
#     others_map = np.zeros_like(field)
#     for _, _, _, (x, y) in others:
#         others_map[x, y] = 1
#     channels.append(others_map)

#     return np.stack(channels)

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from . import expert as expert_agent
except ImportError:
    print("WARNING: Rule-based agent not found. Expert guidance will be disabled.")
    expert_agent = None

ACTIONS = ['UP', 'RIGHT', 'DOWN', 'LEFT', 'WAIT', 'BOMB']
TEAMMATE_NAME = "ver3_1"  # ★ 공격하면 안 되는 아군 이름!

class DQN(nn.Module):
    """
    CNN 기반의 Deep Q-Network
    입력: (Batch, 6, 17, 17) -> ★ 6채널 유지 (기존 모델 사용 가능)
    출력: (Batch, 6)
    """
    def __init__(self, input_channels=6, num_actions=6):
        super(DQN, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        
        self.fc1 = nn.Linear(64 * 17 * 17, 512)
        self.fc2 = nn.Linear(512, num_actions)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

def setup(self):
    self.logger.info("Setting up agent...")
    
    if expert_agent and hasattr(expert_agent, 'setup'):
        expert_agent.setup(self)

    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self.logger.info(f"Using device: {self.device}")

    # 기존 6채널 모델을 그대로 로드
    if self.train or not os.path.isfile("my-saved-model.pt"):
        self.logger.info("Creating new model from scratch.")
        self.model = DQN(input_channels=6).to(self.device)
    else:
        self.logger.info("Loading saved model.")
        with open("my-saved-model.pt", "rb") as file:
            self.model = torch.load(file, map_location=self.device)
    
    self.model.eval()

def act(self, game_state: dict) -> str:
    chosen_action = 'WAIT'
    
    # 1. 상태 전처리 (6채널 유지)
    features = state_to_features(game_state)
    features_tensor = torch.from_numpy(features).float().unsqueeze(0).to(self.device)

    # 2. 행동 선택
    if self.train and random.random() < self.epsilon:
        self.logger.debug("Asking TEACHER for advice...")
        if expert_agent:
            try:
                chosen_action = expert_agent.act(self, game_state)
                if chosen_action is None: chosen_action = np.random.choice(ACTIONS)
            except Exception:
                chosen_action = np.random.choice(ACTIONS)
        else:
            chosen_action = np.random.choice(ACTIONS)
    else:
        self.logger.debug("Querying DQN model...")
        with torch.no_grad():
            q_values = self.model(features_tensor)
            action_idx = torch.argmax(q_values).item()
            chosen_action = ACTIONS[action_idx]

    # 3. === [Safety Shield] 안전 장치 ===
    # 신경망은 아군을 적으로 생각하고 공격하려 할 수 있음.
    # 여기서 강제로 막아야 함.
    if not is_safe_action(chosen_action, game_state):
        self.logger.info(f"Blocked unsafe action: {chosen_action}")
        chosen_action = 'WAIT'

    return chosen_action

def is_safe_action(action, game_state):
    """
    자살 방지 + 팀킬 방지 로직
    """
    x, y = game_state['self'][3]

    # === [1] 팀킬 방지 (Rule-Based Filtering) ===
    # 신경망은 모르지만, 우리는 'ver3_1'이 아군인 걸 알고 있음
    if action == 'BOMB':
        others = game_state['others']
        for name, score, dead, (ox, oy) in others:
            if TEAMMATE_NAME in name: # ★ 아군 이름 발견!
                # 폭발 범위(십자 3칸)에 아군이 있으면 폭탄 설치 금지
                if (ox == x and abs(oy - y) <= 3) or (oy == y and abs(ox - x) <= 3):
                    return False # 팀킬 위험!

    # === [2] 자살 방지 (기존 로직) ===
    dx, dy = 0, 0
    if action == 'UP': dy = -1
    elif action == 'DOWN': dy = 1
    elif action == 'LEFT': dx = -1
    elif action == 'RIGHT': dx = 1
    
    nx, ny = x + dx, y + dy
    
    # 맵 밖 체크
    if not (0 <= nx < 17 and 0 <= ny < 17): return False
    # 폭발 중인 곳 진입 금지
    if game_state['explosion_map'][nx, ny] > 0: return False

    return True

def state_to_features(game_state: dict) -> np.array:
    """
    Game State -> (6, 17, 17) Tensor
    ★ 채널 수 늘리지 않음! (6개 유지)
    Channels: [Walls, Crates, Danger, Coins, Me, Others]
    """
    if game_state is None:
        return None

    field = game_state['field']
    self_info = game_state['self']
    others = game_state['others']
    bombs = game_state['bombs']
    coins = game_state['coins']
    explosion_map = game_state['explosion_map']

    channels = []
    
    # 1. Walls
    channels.append((field == 1).astype(int))
    # 2. Crates
    channels.append((field == -1).astype(int))
    # 3. Danger
    danger_map = np.zeros_like(field)
    for (x, y), t in bombs:
        danger_map[x, y] = 5 - t
    danger_map += (explosion_map > 0).astype(int)
    channels.append(danger_map)
    # 4. Coins
    coin_map = np.zeros_like(field)
    for (x, y) in coins:
        coin_map[x, y] = 1
    channels.append(coin_map)
    # 5. Me
    me_map = np.zeros_like(field)
    try: me_map[self_info[3]] = 1
    except: pass
    channels.append(me_map)

    # 6. Others (아군, 적군 모두 여기에 섞임 - 신경망은 구별 못함)
    others_map = np.zeros_like(field)
    for _, _, _, (x, y) in others:
        others_map[x, y] = 1
    channels.append(others_map)

    return np.stack(channels)