import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from collections import deque

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
ACTIONS = ['UP', 'RIGHT', 'DOWN', 'LEFT', 'WAIT', 'BOMB']
ACTION_TO_INDEX = {a: i for i, a in enumerate(ACTIONS)}
INDEX_TO_ACTION = {i: a for i, a in enumerate(ACTIONS)}

DELTAS = {
    'UP': (0, -1), 'DOWN': (0, 1),
    'LEFT': (-1, 0), 'RIGHT': (1, 0),
    'WAIT': (0, 0), 'BOMB': (0, 0)
}

# 🚀 [속도 최적화 핵심] 탐색 거리 제한 (10칸 넘으면 무시)
MAX_SEARCH_DEPTH = 10 

# ---------------------------------------------------------------------
# Neural Network
# ---------------------------------------------------------------------
def init_layer(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class ActorCritic(nn.Module):
    def __init__(self, input_size, n_actions, hidden_size=512):
        super().__init__()
        self.shared = nn.Sequential(
            init_layer(nn.Linear(input_size, hidden_size)),
            nn.Tanh(),
            init_layer(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
            init_layer(nn.Linear(hidden_size, hidden_size // 2)),
            nn.Tanh(),
        )
        self.actor = nn.Sequential(
            init_layer(nn.Linear(hidden_size // 2, n_actions), std=0.01),
            nn.Softmax(dim=-1)
        )
        self.critic = nn.Sequential(
            init_layer(nn.Linear(hidden_size // 2, 1), std=1.0)
        )
    
    def forward(self, x):
        shared_features = self.shared(x)
        return self.actor(shared_features), self.critic(shared_features)
    
    def act(self, state, valid_mask=None):
        probs, value = self.forward(state)
        if valid_mask is not None:
            probs = probs * valid_mask
            probs = probs / (probs.sum() + 1e-8)
        dist = Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action), value
    
    def evaluate(self, states, actions):
        probs, values = self.forward(states)
        dist = Categorical(probs)
        return dist.log_prob(actions), values.squeeze(-1), dist.entropy()

# ---------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------
def setup(self):
    self.logger.info("Setting up PPO (Speed Optimized)")
    self.feature_dim = 32 
    self.n_actions = len(ACTIONS)
    self.log_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(self.log_dir, exist_ok=True)
    
    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self.model = ActorCritic(self.feature_dim, self.n_actions, hidden_size=512).to(self.device)
    
    model_file = os.path.join(os.path.dirname(__file__), "ppo_model.pt")
    if os.path.isfile(model_file):
        try:
            state_dict = torch.load(model_file, map_location=self.device, weights_only=False)
            if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
                self.model.load_state_dict(state_dict['model_state_dict'])
            else:
                self.model.load_state_dict(state_dict)
            self.logger.info(">> Model loaded! Resuming...")
        except:
            self.logger.info("Starting fresh.")

    if self.train: self.model.train()
    else: self.model.eval()

# ---------------------------------------------------------------------
# Action Selection
# ---------------------------------------------------------------------
def act(self, game_state: dict) -> str:
    if game_state is None:
        return random.choice(ACTIONS)
    
    x, y = game_state['self'][3]
    field = game_state['field']
    bombs = game_state['bombs']
    coins = game_state['coins']
    explosion_map = game_state['explosion_map']
    
    # 🚑 1. [생존] 위험하면 즉시 탈출 (거리제한 6칸)
    if is_in_danger(x, y, bombs, explosion_map, field):
        best_escape = get_best_escape_move(game_state, x, y)
        if best_escape: return best_escape
        return 'WAIT'

    # 💰 2. [탐욕] 바로 옆 안전 코인 획득
    valid_actions = get_valid_actions(game_state)
    for action in ['UP', 'DOWN', 'LEFT', 'RIGHT']:
        if action in valid_actions:
            dx, dy = DELTAS[action]
            nx, ny = x + dx, y + dy
            if (nx, ny) in coins and not is_in_danger(nx, ny, bombs, explosion_map, field):
                return action

    # 🤖 3. [AI]
    if not valid_actions: return 'WAIT'
    
    if self.train:
        current_round = game_state['round']
        epsilon = max(0.05, 0.4 - (current_round / 8000) * 0.35)
        if random.random() < epsilon:
            return np.random.choice(valid_actions)

    with torch.no_grad():
        features = state_to_features(game_state)
        state_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        valid_mask = torch.zeros(self.n_actions)
        for a in valid_actions:
            valid_mask[ACTION_TO_INDEX[a]] = 1.0
        valid_mask = valid_mask.unsqueeze(0).to(self.device)
        
        if self.train:
            action_idx, log_prob, value = self.model.act(state_tensor, valid_mask)
            self.current_log_prob = log_prob
            self.current_value = value
        else:
            probs, _ = self.model(state_tensor)
            probs = probs * valid_mask
            action_idx = probs.argmax().item()
        
        return INDEX_TO_ACTION[action_idx]

# ---------------------------------------------------------------------
# Feature Extraction (Optimization)
# ---------------------------------------------------------------------
def state_to_features(game_state: dict) -> np.ndarray:
    if game_state is None: return np.zeros(32)
    x, y = game_state['self'][3]
    field = game_state['field']
    coins = game_state['coins']
    bombs = game_state['bombs']
    others = game_state['others']
    explosion_map = game_state['explosion_map']
    
    features = []
    
    # 🚀 통합 BFS 실행 (10칸 제한)
    target_dirs = get_navigation_maps(game_state)
    
    # 1. 주변 타일
    directions = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    for dx, dy in directions:
        nx, ny = x + dx, y + dy
        valid = 0
        safe = 0
        if 0 <= nx < field.shape[0] and 0 <= ny < field.shape[1]:
            if field[nx, ny] == 0: valid = 1
            if field[nx, ny] == 0 and not is_in_danger(nx, ny, bombs, explosion_map, field):
                safe = 1
        features.append(valid)
        features.append(safe)
    
    # 2. 방향 정보
    features.extend(target_dirs['coin'])
    features.extend(target_dirs['enemy'])
    features.extend(target_dirs['crate'])
    
    # 3. 위기 정보
    features.append(1 if is_in_danger(x, y, bombs, explosion_map, field) else 0)
    features.extend(target_dirs['escape'])
    
    # 4. 상태 정보
    features.append(1 if game_state['self'][2] else 0)
    features.append(min(count_crates_in_range(x, y, field) / 4, 1.0))
    features.append(min(count_enemies_in_range(x, y, field, others) / 3, 1.0))
    
    # 🚀 무거운 함수는 조건부 실행
    can_bomb_safe = 0
    if game_state['self'][2]:
        can_bomb_safe = 1 if can_escape_after_bomb(game_state, x, y) else 0
    features.append(can_bomb_safe)
    
    features.append(len(others) / 3.0)
    features.append(game_state['step'] / 400.0)
    features.append(min(game_state['self'][1] / 20.0, 1.0))
    
    return np.array(features, dtype=np.float32)

# ---------------------------------------------------------------------
# Helpers (Speed Optimized)
# ---------------------------------------------------------------------
def get_danger_zone(field, bombs, explosion_map):
    """위험 지역 계산 (Set 사용)"""
    danger_zone = set()
    rows, cols = np.where(explosion_map > 0)
    for r, c in zip(rows, cols): danger_zone.add((r, c))
    
    for (bx, by), t in bombs:
        danger_zone.add((bx, by))
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            for i in range(1, 4):
                nx, ny = bx + dx*i, by + dy*i
                if 0 <= nx < field.shape[0] and 0 <= ny < field.shape[1]:
                    if field[nx, ny] == -1: break
                    danger_zone.add((nx, ny))
                    if field[nx, ny] == 1: break
                else: break
    return danger_zone

def get_best_escape_move(game_state, x, y):
    """위험 시 탈출 (거리 제한 6)"""
    field = game_state['field']
    bombs = game_state['bombs']
    explosion_map = game_state['explosion_map']
    others = [o[3] for o in game_state['others']]
    bomb_pos = [b[0] for b in bombs]
    
    danger_zone = get_danger_zone(field, bombs, explosion_map)
    if (x, y) not in danger_zone: return None

    queue = deque([(x, y, None, 0)])
    visited = set([(x, y)])
    
    while queue:
        cx, cy, first_action, dist = queue.popleft()
        
        # 🚀 [속도] 너무 멀면 포기 (어차피 못감)
        if dist > 6: break
        
        if (cx, cy) not in danger_zone and (cx, cy) not in bomb_pos and (cx, cy) not in others:
            return first_action
        
        actions = ['UP', 'RIGHT', 'DOWN', 'LEFT']
        random.shuffle(actions)
        for action in actions:
            dx, dy = DELTAS[action]
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < field.shape[0] and 0 <= ny < field.shape[1]:
                if (nx, ny) not in visited:
                    if field[nx, ny] == 0 and (nx, ny) not in bomb_pos and (nx, ny) not in others:
                        visited.add((nx, ny))
                        na = first_action if first_action is not None else action
                        queue.append((nx, ny, na, dist+1))
    return None

def get_navigation_maps(game_state):
    """통합 BFS (거리 제한 10)"""
    field = game_state['field']
    x, y = game_state['self'][3]
    coins = set(game_state['coins'])
    others = {o[3] for o in game_state['others']}
    crates = set(tuple(c) for c in np.argwhere(field == 1))
    bombs = game_state['bombs']
    explosion_map = game_state['explosion_map']
    
    danger_zone = get_danger_zone(field, bombs, explosion_map)
    
    queue = deque([(x, y, None, 0)]) 
    visited = set([(x, y)])
    res = {'coin': None, 'enemy': None, 'crate': None, 'escape': None}
    is_current_unsafe = (x, y) in danger_zone
    
    # 조기 종료 체크용
    targets_found = 0
    
    while queue:
        cx, cy, first_dir, dist = queue.popleft()
        
        # 🚀 [속도] 거리 제한 10
        if dist > MAX_SEARCH_DEPTH: break
        
        if res['coin'] is None and (cx, cy) in coins and first_dir is not None:
            d = [0]*4; d[first_dir] = 1; res['coin'] = d; targets_found += 1
        if res['enemy'] is None and (cx, cy) in others and first_dir is not None:
            d = [0]*4; d[first_dir] = 1; res['enemy'] = d; targets_found += 1
        if res['crate'] is None and (cx, cy) in crates and first_dir is not None:
            d = [0]*4; d[first_dir] = 1; res['crate'] = d; targets_found += 1
        if is_current_unsafe and res['escape'] is None and (cx, cy) not in danger_zone and first_dir is not None:
            d = [0]*4; d[first_dir] = 1; res['escape'] = d; targets_found += 1

        if targets_found >= 4: break # 다 찾음
        
        for dx, dy, idx in [(0, -1, 0), (1, 0, 1), (0, 1, 2), (-1, 0, 3)]:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < field.shape[0] and 0 <= ny < field.shape[1]:
                if (nx, ny) not in visited:
                    if field[nx, ny] == 0:
                        visited.add((nx, ny))
                        nd = first_dir if first_dir is not None else idx
                        queue.append((nx, ny, nd, dist+1))
                    elif field[nx, ny] == 1 and res['crate'] is None:
                         # 상자 발견
                         nd = first_dir if first_dir is not None else idx
                         d = [0]*4; d[nd] = 1; res['crate'] = d; targets_found += 1

    for k in res:
        if res[k] is None: res[k] = [0, 0, 0, 0]
    return res

def is_in_danger(x, y, bombs, explosion_map, field):
    if explosion_map[x, y] > 0: return True
    for (bx, by), timer in bombs:
        if (x, y) in get_bomb_zone(field, bx, by): return True
    return False

def get_bomb_zone(field, bx, by, power=3):
    zone = {(bx, by)}
    for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
        for i in range(1, power + 1):
            nx, ny = bx + dx * i, by + dy * i
            if 0 <= nx < field.shape[0] and 0 <= ny < field.shape[1]:
                if field[nx, ny] == -1: break
                zone.add((nx, ny))
                if field[nx, ny] == 1: break
            else: break
    return zone

def count_crates_in_range(x, y, field, power=3):
    count = 0
    zone = get_bomb_zone(field, x, y, power)
    for r, c in zone:
        if field[r, c] == 1: count += 1
    return count

def count_enemies_in_range(x, y, field, others, power=3):
    zone = get_bomb_zone(field, x, y, power)
    return sum(1 for o in others if o[3] in zone)

def can_escape_after_bomb(game_state, x, y):
    """폭탄 설치 후 생존 시뮬 (거리 제한 4)"""
    field = game_state['field']
    bomb_pos = [b[0] for b in game_state['bombs']]
    others_pos = [o[3] for o in game_state['others']]
    zone = get_bomb_zone(field, x, y)
    
    queue = deque([(x, y, 0)])
    visited = set()
    
    while queue:
        cx, cy, steps = queue.popleft()
        if (cx, cy) in visited: continue
        visited.add((cx, cy))
        
        if (cx, cy) not in zone and steps > 0: return True
        
        # 🚀 [속도] 4초 뒤엔 터지니까 그 이상 계산 불필요
        if steps >= 4: continue
        
        for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < field.shape[0] and 0 <= ny < field.shape[1]:
                if field[nx, ny] == 0 and (nx, ny) not in bomb_pos and (nx, ny) not in others_pos:
                    queue.append((nx, ny, steps + 1))
    return False

def get_valid_actions(game_state):
    if game_state is None: return ACTIONS
    x, y = game_state['self'][3]
    field = game_state['field']
    bombs = game_state['bombs']
    others = game_state['others']
    others_pos = [o[3] for o in others] 
    bomb_pos = [b[0] for b in bombs]
    explosion_map = game_state['explosion_map']
    
    is_current_safe = not is_in_danger(x, y, bombs, explosion_map, field)

    valid = ['WAIT']
    for action in ['UP', 'DOWN', 'LEFT', 'RIGHT']:
        dx, dy = DELTAS[action]
        nx, ny = x + dx, y + dy
        if 0 <= nx < field.shape[0] and 0 <= ny < field.shape[1]:
            if field[nx, ny] == 0 and (nx, ny) not in others_pos and (nx, ny) not in bomb_pos:
                if is_current_safe and is_in_danger(nx, ny, bombs, explosion_map, field):
                    continue
                valid.append(action)
    
    if game_state['self'][2]:
        # 🚀 [속도] 이득 계산 먼저 (빠름) -> 안전 계산 나중에 (느림)
        has_utility = (count_crates_in_range(x, y, field) > 0) or \
                      (count_enemies_in_range(x, y, field, others) > 0)
        
        if has_utility:
            if can_escape_after_bomb(game_state, x, y):
                valid.append('BOMB')
        
    return valid