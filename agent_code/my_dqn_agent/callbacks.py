import os
import random
import numpy as np
import torch

from .model import DQN
from .features import state_to_channels

# 스승님(Rule Based Agent) 모셔오기
try:
    import agent_code.rule_based_agent.callbacks as teacher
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
    
    # 스승님 초기화
    if teacher:
        teacher.setup(self)

def act(self, game_state: dict) -> str:
    chosen_action = 'WAIT'
    
    # 1. 탐험 (Exploration) + Teacher Forcing
    if self.train and random.random() < self.epsilon:
        # 위험 감지: 내 주변 4칸 안에 폭탄이 있으면 스승님 말 듣기 (랜덤 X)
        danger_nearby = check_danger(game_state)
        
        if danger_nearby and teacher:
            self.logger.debug("Danger! Consulting Teacher...")
            chosen_action = teacher.act(self, game_state)
        elif teacher and random.random() < 0.6: # 안전해도 60%는 스승 따라하기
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
    # 결정된 행동이 나를 죽이는 행동이라면 강제로 막습니다.
    if not is_safe(game_state, chosen_action):
        self.logger.info(f"BLOCKED SUICIDE ACTION: {chosen_action}")
        # 대체 행동 찾기: 가능한 행동 중 안전한 것 아무거나 선택
        for alt_action in ACTIONS:
            if is_safe(game_state, alt_action):
                chosen_action = alt_action
                break
                
    return chosen_action

def check_danger(game_state):
    """내 주변 4칸 반경에 폭탄이 있는지 확인"""
    x, y = game_state['self'][3]
    for (bx, by), t in game_state['bombs']:
        if abs(bx - x) + abs(by - y) <= 4:
            return True
    return False

def is_safe(game_state, action):
    """선택한 행동을 했을 때 다음 턴에 죽는지 확인"""
    x, y = game_state['self'][3]
    
    dx, dy = 0, 0
    if action == 'UP': dy = -1
    elif action == 'DOWN': dy = 1
    elif action == 'LEFT': dx = -1
    elif action == 'RIGHT': dx = 1
    elif action == 'BOMB': pass # 폭탄 놓는 건 당장은 안전 (다음 턴 문제)
    elif action == 'WAIT': pass
    
    nx, ny = x + dx, y + dy
    
    # 맵 밖/벽/상자 체크
    if not (0 <= nx < 17 and 0 <= ny < 17): return False
    if game_state['field'][nx, ny] != 0: return False
    
    # 이미 폭발 중인 곳
    if game_state['explosion_map'][nx, ny] > 0: return False
    
    # 곧(타이머 0) 터질 폭탄 범위 체크
    for (bx, by), t in game_state['bombs']:
        if t <= 0:
            # 십자 범위 (거리 3 이하)
            if nx == bx and abs(ny - by) <= 3: return False
            if ny == by and abs(nx - bx) <= 3: return False
            
    return True