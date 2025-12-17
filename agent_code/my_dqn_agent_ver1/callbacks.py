import os
import random
import numpy as np
import torch

from .model import DQN
from .features import state_to_channels

try:
    import agent_code.rule_based_agent.callbacks as teacher
except ImportError:
    teacher = None
    print("Warning: Rule-based agent not found. Teacher forcing disabled.")

ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'BOMB', 'WAIT']
BOMB_ACTION = 'BOMB'

def setup(self):
    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self.model = DQN(17, 17, len(ACTIONS)).to(self.device)

    if not self.train and os.path.isfile("my_model.pt"):
        self.logger.info("Loading model from saved state.")
        self.model.load_state_dict(torch.load("my_model.pt", map_location=self.device))
    else:
        self.logger.info("Setting up model from scratch.")

    self.model.eval()

    # ✅ 게임 시작 초반 BOMB 금지 파라미터 (원하면 5~20 사이로 조절)
    self.no_bomb_first_steps = 8

    if teacher:
        teacher.setup(self)

def act(self, game_state: dict) -> str:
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

    # =========================
    # ✅ (NEW) 게임 시작 초반 BOMB 금지 필터
    # =========================
    # bomberman framework의 game_state에는 보통 'step'이 있음.
    # 혹시 없다면 0으로 간주.
    step = int(game_state.get('step', 0))

    if step <= self.no_bomb_first_steps and chosen_action == BOMB_ACTION:
        self.logger.info(f"BLOCKED EARLY BOMB (step={step}): switching action")
        chosen_action = pick_safe_action(game_state, exclude_bomb=True) or 'WAIT'

    # =========================
    # 3. 최종 안전 필터 (자살 방지)
    # =========================
    if not is_safe(game_state, chosen_action):
        self.logger.info(f"BLOCKED SUICIDE ACTION: {chosen_action}")
        chosen_action = pick_safe_action(game_state, exclude_bomb=True) or 'WAIT'

    return chosen_action

def pick_safe_action(game_state, exclude_bomb=True):
    """가능한 행동 중 안전한 것 하나 선택 (기본: BOMB 제외)"""
    # 이동을 우선 시도하고, 마지막에 WAIT
    preference = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'WAIT']
    if not exclude_bomb:
        preference.append('BOMB')

    for a in preference:
        if is_safe(game_state, a):
            return a
    return None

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
    elif action == 'BOMB': pass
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
            if nx == bx and abs(ny - by) <= 3: return False
            if ny == by and abs(nx - bx) <= 3: return False

    return True
