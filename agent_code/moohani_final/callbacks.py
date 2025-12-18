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


MAX_SEARCH_DEPTH = 8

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
    self.logger.info("Setting up PPO (Aggressive Mode)")
    self.feature_dim = 32 
    self.n_actions = len(ACTIONS)
    self.log_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(self.log_dir, exist_ok=True)
    
    # Train/Play 상관없이 GPU가 있으면 무조건 사용!
    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self.logger.info(f"Using Device: {self.device}")

    self.coordinate_history = deque(maxlen=5)
    
    # 모델을 GPU로 올림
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
    
    # 루프 감지
    if not hasattr(self, 'coordinate_history'):
        self.coordinate_history = deque(maxlen=5)
    self.coordinate_history.append((x, y))
    is_stuck = (len(self.coordinate_history) >= 4 and self.coordinate_history.count((x, y)) >= 3)

    # 속도 최적화: Danger Zone을 딱 한 번만 계산해서 재활용
    field = game_state['field']
    bombs = game_state['bombs']
    coins = game_state['coins']
    others = game_state['others']
    explosion_map = game_state['explosion_map']
    
    # 캐싱된 위험 지역 정보
    danger_zone_set = get_danger_zone(field, bombs, explosion_map)
    
    # 즉사 위기일 때 강제 탈출 
    # 기존: 위험 지역이면 무조건 탈출 -> 수정: 터지기 직전(Timer<=2)이거나 불길일 때만 탈출
    if is_immediate_danger(x, y, bombs, explosion_map, field):
        best_escape = get_best_escape_move_cached(game_state, x, y, danger_zone_set)
        if best_escape: return best_escape
        return 'WAIT'

    # 유효 행동 미리 계산
    valid_actions = get_valid_actions_cached(game_state, danger_zone_set)
    
    # 루프 탈출
    if is_stuck:
        move_actions = [a for a in valid_actions if a not in ['WAIT', 'BOMB']]
        if move_actions: return random.choice(move_actions)

    # greedy
    for action in ['UP', 'DOWN', 'LEFT', 'RIGHT']:
        if action in valid_actions:
            dx, dy = DELTAS[action]
            nx, ny = x + dx, y + dy
            if (nx, ny) in coins and (nx, ny) not in danger_zone_set:
                return action

    
    if game_state['self'][2]: 
        has_targets = (count_crates_in_range(x, y, field) > 0) or \
                      (count_enemies_in_range(x, y, field, others) > 0)
        
        # 공격 기회가 있으면 폭탄 자리를 적극적으로 찾음
        if has_targets and 'BOMB' not in valid_actions:
             better_pos_action = get_strategic_move(game_state, x, y)
             if better_pos_action: return better_pos_action

    
    if not valid_actions: return 'WAIT'
    
    if self.train:
        current_round = game_state['round']
        epsilon = max(0.05, 0.4 - (current_round / 8000) * 0.35)
        if random.random() < epsilon:
            return np.random.choice(valid_actions)

    with torch.no_grad():
        features = state_to_features_cached(game_state, danger_zone_set)
        state_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        valid_mask = torch.zeros(self.n_actions).to(self.device)
        for a in valid_actions:
            valid_mask[ACTION_TO_INDEX[a]] = 1.0
        
        if self.train:
            action_idx, log_prob, value = self.model.act(state_tensor, valid_mask.unsqueeze(0))
            self.current_log_prob = log_prob
            self.current_value = value
        else:
            probs, _ = self.model(state_tensor)
            if valid_mask.dim() == 1: valid_mask = valid_mask.unsqueeze(0)
            probs = probs * valid_mask
            action_idx = probs.argmax().item()
        
        return INDEX_TO_ACTION[action_idx]

# ---------------------------------------------------------------------
# Feature Extraction (Optimization)
# ---------------------------------------------------------------------
def state_to_features_cached(game_state: dict, danger_zone_set: set) -> np.ndarray:
    if game_state is None: return np.zeros(32)
    x, y = game_state['self'][3]
    field = game_state['field']
    others = game_state['others']
    
    features = []
    target_dirs = get_navigation_maps_cached(game_state, danger_zone_set)
    
    # 1. 주변 타일
    directions = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    for dx, dy in directions:
        nx, ny = x + dx, y + dy
        valid = 0
        safe = 0
        if 0 <= nx < field.shape[0] and 0 <= ny < field.shape[1]:
            if field[nx, ny] == 0: valid = 1
            if field[nx, ny] == 0 and (nx, ny) not in danger_zone_set:
                safe = 1
        features.append(valid)
        features.append(safe)
    
    # 2. 방향 정보
    features.extend(target_dirs['coin'])
    features.extend(target_dirs['enemy'])
    features.extend(target_dirs['crate'])
    
    # 3. 위기 정보
    features.append(1 if (x, y) in danger_zone_set else 0)
    features.extend(target_dirs['escape'])
    
    # 4. 상태 정보
    features.append(1 if game_state['self'][2] else 0)
    features.append(min(count_crates_in_range(x, y, field) / 4, 1.0))
    features.append(min(count_enemies_in_range(x, y, field, others) / 3, 1.0))
    
    can_bomb_safe = 0
    if game_state['self'][2]:
        if can_escape_after_bomb(game_state, x, y):
            can_bomb_safe = 1
    features.append(can_bomb_safe)
    
    features.append(len(others) / 3.0)
    features.append(game_state['step'] / 400.0)
    features.append(min(game_state['self'][1] / 20.0, 1.0))
    
    return np.array(features, dtype=np.float32)

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
# 즉사 위기인지 확인 (타이머 2초 이하)
def is_immediate_danger(x, y, bombs, explosion_map, field):
    # 1. 이미 불길
    if explosion_map[x, y] > 0: return True
    
    # 2. 곧 터질 폭탄 (t <= 2)
    for (bx, by), t in bombs:
        if t > 2: continue # 시간 여유 있으면 위험 아님 (공격 기회)
        
        if bx == x or by == y:
            dist = abs(bx - x) + abs(by - y)
            if dist <= 3:
                # 벽 체크
                blocked = False
                if bx == x:
                    step = 1 if by < y else -1
                    for cy in range(y + step, by, step):
                        if field[x, cy] == -1: blocked = True; break
                else:
                    step = 1 if bx < x else -1
                    for cx in range(x + step, bx, step):
                        if field[cx, y] == -1: blocked = True; break
                if not blocked: return True
    return False

def get_danger_zone(field, bombs, explosion_map):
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

def get_best_escape_move_cached(game_state, x, y, danger_zone_set):
    field = game_state['field']
    bombs_pos = [b[0] for b in game_state['bombs']]
    others_pos = [o[3] for o in game_state['others']]
    
    queue = deque([(x, y, None, 0)])
    visited = set([(x, y)])
    
    while queue:
        cx, cy, first_action, dist = queue.popleft()
        if dist > 6: break
        
        if (cx, cy) not in danger_zone_set and (cx, cy) not in bombs_pos and (cx, cy) not in others_pos:
            return first_action
        
        actions = ['UP', 'RIGHT', 'DOWN', 'LEFT']
        random.shuffle(actions)
        for action in actions:
            dx, dy = DELTAS[action]
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < 17 and 0 <= ny < 17:
                if (nx, ny) not in visited:
                    if field[nx, ny] == 0 and (nx, ny) not in bombs_pos and (nx, ny) not in others_pos:
                        visited.add((nx, ny))
                        na = first_action if first_action is not None else action
                        queue.append((nx, ny, na, dist+1))
    return None

def get_navigation_maps_cached(game_state, danger_zone_set):
    field = game_state['field']
    x, y = game_state['self'][3]
    coins = set(game_state['coins'])
    others = {o[3] for o in game_state['others']}
    crates = set(tuple(c) for c in np.argwhere(field == 1))
    
    queue = deque([(x, y, None, 0)]) 
    visited = set([(x, y)])
    res = {'coin': None, 'enemy': None, 'crate': None, 'escape': None}
    
    is_current_unsafe = (x, y) in danger_zone_set
    targets_found = 0
    
    while queue:
        cx, cy, first_dir, dist = queue.popleft()
        if dist > MAX_SEARCH_DEPTH: break
        
        if res['coin'] is None and (cx, cy) in coins and first_dir is not None:
            d = [0]*4; d[first_dir] = 1; res['coin'] = d; targets_found += 1
        
        if res['enemy'] is None and (cx, cy) in others and first_dir is not None:
            d = [0]*4; d[first_dir] = 1; res['enemy'] = d; targets_found += 1

        if res['crate'] is None and (cx, cy) in crates and first_dir is not None:
            d = [0]*4; d[first_dir] = 1; res['crate'] = d; targets_found += 1
            
        if is_current_unsafe and res['escape'] is None and (cx, cy) not in danger_zone_set and first_dir is not None:
            d = [0]*4; d[first_dir] = 1; res['escape'] = d; targets_found += 1

        if targets_found >= 4: break
        
        for dx, dy, idx in [(0, -1, 0), (1, 0, 1), (0, 1, 2), (-1, 0, 3)]:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < 17 and 0 <= ny < 17:
                if (nx, ny) not in visited:
                    if field[nx, ny] == 0:
                        visited.add((nx, ny))
                        nd = first_dir if first_dir is not None else idx
                        queue.append((nx, ny, nd, dist+1))
                    elif field[nx, ny] == 1 and res['crate'] is None:
                         nd = first_dir if first_dir is not None else idx
                         d = [0]*4; d[nd] = 1; res['crate'] = d; targets_found += 1

    for k in res:
        if res[k] is None: res[k] = [0, 0, 0, 0]
    return res

def get_valid_actions_cached(game_state, danger_zone_set):
    if game_state is None: return ACTIONS
    x, y = game_state['self'][3]
    field = game_state['field']
    bombs = game_state['bombs']
    others = game_state['others']
    others_pos = [o[3] for o in others] 
    bomb_pos = [b[0] for b in bombs]
    
    is_current_safe = not is_immediate_danger(x, y, bombs, game_state['explosion_map'], field)

    valid = ['WAIT']
    for action in ['UP', 'DOWN', 'LEFT', 'RIGHT']:
        dx, dy = DELTAS[action]
        nx, ny = x + dx, y + dy
        if 0 <= nx < 17 and 0 <= ny < 17:
            if field[nx, ny] == 0 and (nx, ny) not in others_pos and (nx, ny) not in bomb_pos:
                # 즉사할 곳(불길, 터지기 직전)만 아니면 이동 허용
                # 일반 DangerZone은 PPO가 알아서 판단
                if is_current_safe and is_immediate_danger(nx, ny, bombs, game_state['explosion_map'], field):
                    continue
                valid.append(action)
    
    if game_state['self'][2]:
        has_utility = (count_crates_in_range(x, y, field) > 0) or \
                      (count_enemies_in_range(x, y, field, others) > 0)
        
        if has_utility:
            if can_escape_after_bomb(game_state, x, y):
                valid.append('BOMB')
        
    return valid

def can_escape_after_bomb(game_state, x, y):
    field = game_state['field']
    bomb_pos = [b[0] for b in game_state['bombs']]
    others_pos = [o[3] for o in game_state['others']]
    
    zone = set([(x,y)])
    for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        for i in range(1, 4):
            nx, ny = x + dx*i, y + dy*i
            if 0 <= nx < 17 and 0 <= ny < 17:
                if field[nx, ny] == -1: break
                zone.add((nx, ny))
                if field[nx, ny] == 1: break
            else: break

    queue = deque([(x, y, 0)])
    visited = set()
    
    while queue:
        cx, cy, steps = queue.popleft()
        if (cx, cy) in visited: continue
        visited.add((cx, cy))
        
        if (cx, cy) not in zone and steps > 0: return True
        if steps >= 4: continue
        
        for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < 17 and 0 <= ny < 17:
                if field[nx, ny] == 0 and (nx, ny) not in bomb_pos and (nx, ny) not in others_pos:
                    queue.append((nx, ny, steps + 1))
    return False

def get_strategic_move(game_state, x, y):
    field = game_state['field']
    bombs = game_state['bombs']
    others_pos = [o[3] for o in game_state['others']]
    bomb_pos = [b[0] for b in bombs]
    
    queue = deque([(x, y, None, 0)]) 
    visited = set([(x, y)])
    
    while queue:
        cx, cy, first_action, dist = queue.popleft()
        if dist > 3: break
        
        if dist > 0:
            free_neighbors = 0
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < 17 and 0 <= ny < 17 and field[nx, ny] == 0:
                    free_neighbors += 1
            
            if free_neighbors >= 2:
                if can_escape_after_bomb(game_state, cx, cy): 
                    return first_action

        actions = ['UP', 'RIGHT', 'DOWN', 'LEFT']
        random.shuffle(actions)
        for action in actions:
            dx, dy = DELTAS[action]
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < 17 and 0 <= ny < 17:
                if (nx, ny) not in visited:
                    if field[nx, ny] == 0 and (nx, ny) not in bomb_pos and (nx, ny) not in others_pos:
                        visited.add((nx, ny))
                        na = first_action if first_action is not None else action
                        queue.append((nx, ny, na, dist + 1))
    return None

def count_crates_in_range(x, y, field, power=3):
    count = 0
    for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        for i in range(1, power+1):
            nx, ny = x + dx*i, y + dy*i
            if 0 <= nx < 17 and 0 <= ny < 17:
                if field[nx, ny] == 1: count += 1; break
                if field[nx, ny] == -1: break
            else: break
    return count

def count_enemies_in_range(x, y, field, others, power=3):
    count = 0
    others_set = set([o[3] for o in others])
    for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        for i in range(1, power+1):
            nx, ny = x + dx*i, y + dy*i
            if 0 <= nx < 17 and 0 <= ny < 17:
                if (nx, ny) in others_set: count += 1
                if field[nx, ny] == -1: break
                if field[nx, ny] == 1: break
            else: break
    return count

# train.py 호환 Wrapper
def is_in_danger(x, y, bombs, explosion_map, field):
    danger_set = get_danger_zone(field, bombs, explosion_map)
    return (x, y) in danger_set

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