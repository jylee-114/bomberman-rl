# # agent_code/1214_1/callbacks.py
# import os
# import random
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from collections import deque
# from random import shuffle

# ACTIONS = ['UP', 'RIGHT', 'DOWN', 'LEFT', 'WAIT', 'BOMB']
# TEAMMATE_NAME = "moohani_2"  # 같은 팀 에이전트 이름(그대로 유지)
# USE_EXPERT = True         # teacher forcing 끄려면 False


# # =========================
# #   Model (DQN)
# # =========================
# class DQN(nn.Module):
#     def __init__(self, input_channels=6, num_actions=6):
#         super(DQN, self).__init__()
#         self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
#         self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
#         self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

#         self.fc1 = nn.Linear(64 * 17 * 17, 512)
#         self.fc2 = nn.Linear(512, num_actions)

#     def forward(self, x):
#         x = F.relu(self.conv1(x))
#         x = F.relu(self.conv2(x))
#         x = F.relu(self.conv3(x))
#         x = x.view(x.size(0), -1)
#         x = F.relu(self.fc1(x))
#         return self.fc2(x)


# def look_for_targets(free_space, start, targets, logger=None):
#     """Find direction of closest target that can be reached via free tiles."""
#     if len(targets) == 0:
#         return None

#     frontier = [start]
#     parent_dict = {start: start}
#     dist_so_far = {start: 0}
#     best = start
#     best_dist = np.sum(np.abs(np.subtract(targets, start)), axis=1).min()

#     while len(frontier) > 0:
#         current = frontier.pop(0)

#         d = np.sum(np.abs(np.subtract(targets, current)), axis=1).min()
#         if d + dist_so_far[current] <= best_dist:
#             best = current
#             best_dist = d + dist_so_far[current]

#         if d == 0:
#             best = current
#             break

#         x, y = current
#         neighbors = [(x, y) for (x, y) in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] if free_space[x, y]]
#         shuffle(neighbors)
#         for neighbor in neighbors:
#             if neighbor not in parent_dict:
#                 frontier.append(neighbor)
#                 parent_dict[neighbor] = current
#                 dist_so_far[neighbor] = dist_so_far[current] + 1

#     if logger:
#         logger.debug(f'Suitable target found at {best}')

#     current = best
#     while True:
#         if parent_dict[current] == start:
#             return current
#         current = parent_dict[current]


# def expert_setup(self):
#     """expert.py setup(self)"""
#     self.logger.debug('Successfully entered setup code')
#     np.random.seed()
#     self.bomb_history = deque([], 5)
#     self.coordinate_history = deque([], 20)
#     self.ignore_others_timer = 0
#     self.current_round = 0


# def _expert_reset_self(self):
#     self.bomb_history = deque([], 5)
#     self.coordinate_history = deque([], 20)
#     self.ignore_others_timer = 0


# def expert_act(self, game_state):
#     """expert.py act(self, game_state)"""
#     self.logger.info('Picking action according to rule set')

#     # round 변경 감지
#     if game_state["round"] != getattr(self, "current_round", 0):
#         _expert_reset_self(self)
#         self.current_round = game_state["round"]

#     arena = game_state['field']
#     _, score, bombs_left, (x, y) = game_state['self']
#     bombs = game_state['bombs']
#     bomb_xys = [xy for (xy, t) in bombs]
#     others = [xy for (n, s_, b_, xy) in game_state['others']]
#     coins = game_state['coins']

#     bomb_map = np.ones(arena.shape) * 5
#     for (xb, yb), t in bombs:
#         for (i, j) in [(xb + h, yb) for h in range(-3, 4)] + [(xb, yb + h) for h in range(-3, 4)]:
#             if (0 < i < bomb_map.shape[0]) and (0 < j < bomb_map.shape[1]):
#                 bomb_map[i, j] = min(bomb_map[i, j], t)

#     if getattr(self, "coordinate_history", deque()).count((x, y)) > 2:
#         self.ignore_others_timer = 5
#     else:
#         self.ignore_others_timer -= 1
#     self.coordinate_history.append((x, y))

#     directions = [(x, y), (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
#     valid_tiles, valid_actions = [], []
#     for d in directions:
#         if ((arena[d] == 0) and
#                 (game_state['explosion_map'][d] < 1) and
#                 (bomb_map[d] > 0) and
#                 (not d in others) and
#                 (not d in bomb_xys)):
#             valid_tiles.append(d)

#     if (x - 1, y) in valid_tiles: valid_actions.append('LEFT')
#     if (x + 1, y) in valid_tiles: valid_actions.append('RIGHT')
#     if (x, y - 1) in valid_tiles: valid_actions.append('UP')
#     if (x, y + 1) in valid_tiles: valid_actions.append('DOWN')
#     if (x, y) in valid_tiles: valid_actions.append('WAIT')
#     if (bombs_left > 0) and ((x, y) not in getattr(self, "bomb_history", deque())):
#         valid_actions.append('BOMB')

#     self.logger.debug(f'Valid actions: {valid_actions}')

#     action_ideas = ['UP', 'DOWN', 'LEFT', 'RIGHT']
#     shuffle(action_ideas)

#     cols = range(1, arena.shape[0] - 1)
#     rows = range(1, arena.shape[0] - 1)
#     dead_ends = [(xx, yy) for xx in cols for yy in rows if (arena[xx, yy] == 0)
#                  and ([arena[xx + 1, yy], arena[xx - 1, yy], arena[xx, yy + 1], arena[xx, yy - 1]].count(0) == 1)]

#     # NOTE: 원본 expert.py는 crates를 arena==1 로 둠(그대로 유지)
#     crates = [(xx, yy) for xx in cols for yy in rows if (arena[xx, yy] == 1)]

#     targets = list(coins) + dead_ends + crates
#     if self.ignore_others_timer <= 0 or (len(crates) + len(coins) == 0):
#         targets.extend(others)

#     targets = [targets[i] for i in range(len(targets)) if targets[i] not in bomb_xys]

#     free_space = arena == 0
#     if self.ignore_others_timer > 0:
#         for o in others:
#             free_space[o] = False

#     d = look_for_targets(free_space, (x, y), targets, self.logger)
#     if d == (x, y - 1): action_ideas.append('UP')
#     if d == (x, y + 1): action_ideas.append('DOWN')
#     if d == (x - 1, y): action_ideas.append('LEFT')
#     if d == (x + 1, y): action_ideas.append('RIGHT')
#     if d is None:
#         self.logger.debug('All targets gone, nothing to do anymore')
#         action_ideas.append('WAIT')

#     if (x, y) in dead_ends:
#         action_ideas.append('BOMB')
#     if len(others) > 0:
#         if (min(abs(xy[0] - x) + abs(xy[1] - y) for xy in others)) <= 1:
#             action_ideas.append('BOMB')
#     if d == (x, y) and ([arena[x + 1, y], arena[x - 1, y], arena[x, y + 1], arena[x, y - 1]].count(1) > 0):
#         action_ideas.append('BOMB')

#     for (xb, yb), t in bombs:
#         if (xb == x) and (abs(yb - y) < 4):
#             if (yb > y): action_ideas.append('UP')
#             if (yb < y): action_ideas.append('DOWN')
#             action_ideas.append('LEFT')
#             action_ideas.append('RIGHT')
#         if (yb == y) and (abs(xb - x) < 4):
#             if (xb > x): action_ideas.append('LEFT')
#             if (xb < x): action_ideas.append('RIGHT')
#             action_ideas.append('UP')
#             action_ideas.append('DOWN')

#     for (xb, yb), t in bombs:
#         if xb == x and yb == y:
#             action_ideas.extend(action_ideas[:4])

#     while len(action_ideas) > 0:
#         a = action_ideas.pop()
#         if a in valid_actions:
#             if a == 'BOMB':
#                 self.bomb_history.append((x, y))
#             return a

#     return 'WAIT'


# def setup(self):
#     self.logger.info("Setting up agent...")

#     if USE_EXPERT:
#         expert_setup(self)

#     self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     self.logger.info(f"Using device: {self.device}")

#     if self.train or not os.path.isfile("my-saved-model.pt"):
#         self.logger.info("Creating new model from scratch.")
#         self.model = DQN(input_channels=6).to(self.device)
#     else:
#         self.logger.info("Loading saved model.")
#         with open("my-saved-model.pt", "rb") as file:
#             self.model = torch.load(file, map_location=self.device)

#     self.model.eval()


# def act(self, game_state: dict) -> str:
#     # 0. === [Endgame Logic] 적 전멸 시 1명 희생, 1명 공격 ===
#     # 이 로직이 반환되면 안전 장치를 무시하고 즉시 실행 (교착 방지)
#     endgame_action = solve_endgame(self, game_state)
#     if endgame_action is not None:
#         self.logger.info(f"Endgame Mode: Performing {endgame_action}")
#         return endgame_action

#     chosen_action = 'WAIT'

#     # 1. 상태 전처리
#     features = state_to_features(game_state)
#     features_tensor = torch.from_numpy(features).float().unsqueeze(0).to(self.device)

#     # 2. 행동 선택 (DQN / Expert)
#     if self.train and random.random() < getattr(self, "epsilon", 0.0):
#         if USE_EXPERT:
#             try:
#                 chosen_action = expert_act(self, game_state)
#                 if chosen_action is None:
#                     chosen_action = np.random.choice(ACTIONS)
#             except Exception:
#                 chosen_action = np.random.choice(ACTIONS)
#         else:
#             chosen_action = np.random.choice(ACTIONS)
#     else:
#         with torch.no_grad():
#             q_values = self.model(features_tensor)
#             action_idx = torch.argmax(q_values).item()
#             chosen_action = ACTIONS[action_idx]

#     # 3. === [Safety Shield] ===
#     # 자살 방지만 수행
#     if not is_safe_action(chosen_action, game_state):
#         safe_moves = [a for a in ['UP', 'DOWN', 'LEFT', 'RIGHT'] if is_safe_action(a, game_state)]
#         if safe_moves:
#             chosen_action = random.choice(safe_moves)
#         else:
#             chosen_action = 'WAIT'

#     return chosen_action


# def solve_endgame(self, game_state):
#     """적이 모두 죽고 팀원만 남았는지 확인 후 역할 분담"""
#     my_name = game_state['self'][0]
#     others = game_state['others']

#     enemies_alive = False
#     teammates = []

#     for agent in others:
#         name = agent[0]
#         if TEAMMATE_NAME not in name:
#             enemies_alive = True
#             break
#         else:
#             teammates.append(agent)

#     if enemies_alive or len(teammates) == 0:
#         return None

#     my_pos = game_state['self'][3]
#     mate_pos = teammates[0][3]

#     if my_pos > mate_pos:
#         return 'WAIT'
#     else:
#         return get_killer_action(self, game_state, my_pos, mate_pos)


# def get_killer_action(self, game_state, my_pos, target_pos):
#     """집행자 로직: (1)위험하면 도망 -> (2)기회되면 폭탄 -> (3)아니면 추적"""
#     if check_danger(game_state, my_pos):
#         return get_escape_move(game_state, my_pos)

#     dist = abs(my_pos[0] - target_pos[0]) + abs(my_pos[1] - target_pos[1])
#     if dist <= 1 and game_state['self'][2]:
#         return 'BOMB'

#     return get_chase_move(game_state, my_pos, target_pos)


# def is_safe_action(action, game_state):
#     """오직 자살 방지(즉시 위험)만 수행"""
#     x, y = game_state['self'][3]

#     dx, dy = 0, 0
#     if action == 'UP': dy = -1
#     elif action == 'DOWN': dy = 1
#     elif action == 'LEFT': dx = -1
#     elif action == 'RIGHT': dx = 1

#     nx, ny = x + dx, y + dy

#     if not (0 <= nx < 17 and 0 <= ny < 17):
#         return False

#     if action != 'BOMB' and game_state['field'][nx, ny] != 0:
#         return False

#     if game_state['explosion_map'][nx, ny] > 0:
#         return False

#     for (bx, by), t in game_state['bombs']:
#         if t <= 1 and (nx, ny) == (bx, by):
#             return False

#     return True


# def check_danger(game_state, pos):
#     """현재 위치가 폭발 위험이 있는지 확인"""
#     x, y = pos
#     if game_state['explosion_map'][x, y] > 0:
#         return True
#     for (bx, by), t in game_state['bombs']:
#         if bx == x and abs(by - y) <= 3:
#             return True
#         if by == y and abs(bx - x) <= 3:
#             return True
#     return False


# def get_escape_move(game_state, my_pos):
#     """BFS로 가장 가까운 안전지대 찾기"""
#     field = game_state['field']
#     bombs = game_state['bombs']

#     danger_zone = set()
#     for (bx, by), t in bombs:
#         danger_zone.add((bx, by))
#         for i in range(1, 4):
#             if 0 <= bx + i < 17: danger_zone.add((bx + i, by))
#             if 0 <= bx - i < 17: danger_zone.add((bx - i, by))
#             if 0 <= by + i < 17: danger_zone.add((bx, by + i))
#             if 0 <= by - i < 17: danger_zone.add((bx, by - i))

#     queue = deque([(my_pos, [])])
#     visited = {my_pos}

#     while queue:
#         (curr_x, curr_y), path = queue.popleft()

#         if game_state['explosion_map'][curr_x, curr_y] == 0 and (curr_x, curr_y) not in danger_zone:
#             if path:
#                 return path[0]

#         if len(path) > 5:
#             continue

#         for dx, dy, action in [(0, -1, 'UP'), (0, 1, 'DOWN'), (-1, 0, 'LEFT'), (1, 0, 'RIGHT')]:
#             nx, ny = curr_x + dx, curr_y + dy
#             if 0 <= nx < 17 and 0 <= ny < 17:
#                 is_bomb = any((bx, by) == (nx, ny) for (bx, by), t in bombs)
#                 if field[nx, ny] == 0 and not is_bomb and (nx, ny) not in visited:
#                     visited.add((nx, ny))
#                     queue.append(((nx, ny), path + [action]))

#     return 'WAIT'


# def get_chase_move(game_state, my_pos, target_pos):
#     """타겟 추적 BFS"""
#     field = game_state['field']
#     bombs = [b[0] for b in game_state['bombs']]

#     queue = deque([(my_pos, [])])
#     visited = {my_pos}

#     while queue:
#         (curr_x, curr_y), path = queue.popleft()
#         if (curr_x, curr_y) == target_pos:
#             return path[0] if path else 'WAIT'

#         for dx, dy, action in [(0, -1, 'UP'), (0, 1, 'DOWN'), (-1, 0, 'LEFT'), (1, 0, 'RIGHT')]:
#             nx, ny = curr_x + dx, curr_y + dy
#             if 0 <= nx < 17 and 0 <= ny < 17:
#                 if field[nx, ny] == 0 and (nx, ny) not in bombs and (nx, ny) not in visited:
#                     if game_state['explosion_map'][nx, ny] == 0:
#                         visited.add((nx, ny))
#                         queue.append(((nx, ny), path + [action]))
#     return 'WAIT'


# # =========================
# #   Features
# # =========================
# def state_to_features(game_state: dict) -> np.array:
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
#     # 3. Danger
#     danger_map = np.zeros_like(field)
#     for (x, y), t in bombs:
#         danger_map[x, y] = 5 - t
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
#     except:
#         pass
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
from collections import deque
from random import shuffle

ACTIONS = ['UP', 'RIGHT', 'DOWN', 'LEFT', 'WAIT', 'BOMB']
TEAMMATE_NAME = "moohani_2"  # 같은 팀 에이전트 이름(그대로 유지)
USE_EXPERT = True           # teacher forcing 끄려면 False

# ✅ 핵심: --train이어도 학습/저장(ckpt 업데이트) 금지 (train.py에서 이 플래그 보고 return)
FREEZE_TRAINING = True

# ckpt 경로
CKPT_PATH = "my-saved-model.pt"

# ✅ "train 때처럼" 스승 참고를 유지하기 위한 기본 epsilon (train.py가 freeze라 decay가 안 도는 걸 보완)
DEFAULT_EPSILON = 0.99
EPSILON_DECAY_PER_ROUND = 0.9995
MIN_EPSILON = 0.05


# =========================
#   Model (DQN)
# =========================
class DQN(nn.Module):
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


# =========================
#   Expert (Rule-based)
# =========================
def look_for_targets(free_space, start, targets, logger=None):
    """Find direction of closest target that can be reached via free tiles."""
    if len(targets) == 0:
        return None

    frontier = [start]
    parent_dict = {start: start}
    dist_so_far = {start: 0}
    best = start
    best_dist = np.sum(np.abs(np.subtract(targets, start)), axis=1).min()

    while len(frontier) > 0:
        current = frontier.pop(0)

        d = np.sum(np.abs(np.subtract(targets, current)), axis=1).min()
        if d + dist_so_far[current] <= best_dist:
            best = current
            best_dist = d + dist_so_far[current]

        if d == 0:
            best = current
            break

        x, y = current
        neighbors = [(x, y) for (x, y) in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] if free_space[x, y]]
        shuffle(neighbors)
        for neighbor in neighbors:
            if neighbor not in parent_dict:
                frontier.append(neighbor)
                parent_dict[neighbor] = current
                dist_so_far[neighbor] = dist_so_far[current] + 1

    if logger:
        logger.debug(f'Suitable target found at {best}')

    current = best
    while True:
        if parent_dict[current] == start:
            return current
        current = parent_dict[current]


def expert_setup(self):
    """expert.py setup(self)"""
    self.logger.debug('Successfully entered setup code')
    np.random.seed()
    self.bomb_history = deque([], 5)
    self.coordinate_history = deque([], 20)
    self.ignore_others_timer = 0
    self.current_round = 0


def _expert_reset_self(self):
    self.bomb_history = deque([], 5)
    self.coordinate_history = deque([], 20)
    self.ignore_others_timer = 0


def expert_act(self, game_state):
    """expert.py act(self, game_state)"""
    self.logger.info('Picking action according to rule set')

    # round 변경 감지
    if game_state["round"] != getattr(self, "current_round", 0):
        _expert_reset_self(self)
        self.current_round = game_state["round"]

    arena = game_state['field']
    _, score, bombs_left, (x, y) = game_state['self']
    bombs = game_state['bombs']
    bomb_xys = [xy for (xy, t) in bombs]
    others = [xy for (n, s_, b_, xy) in game_state['others']]
    coins = game_state['coins']

    bomb_map = np.ones(arena.shape) * 5
    for (xb, yb), t in bombs:
        for (i, j) in [(xb + h, yb) for h in range(-3, 4)] + [(xb, yb + h) for h in range(-3, 4)]:
            if (0 < i < bomb_map.shape[0]) and (0 < j < bomb_map.shape[1]):
                bomb_map[i, j] = min(bomb_map[i, j], t)

    if getattr(self, "coordinate_history", deque()).count((x, y)) > 2:
        self.ignore_others_timer = 5
    else:
        self.ignore_others_timer -= 1
    self.coordinate_history.append((x, y))

    directions = [(x, y), (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    valid_tiles, valid_actions = [], []
    for d in directions:
        if ((arena[d] == 0) and
                (game_state['explosion_map'][d] < 1) and
                (bomb_map[d] > 0) and
                (not d in others) and
                (not d in bomb_xys)):
            valid_tiles.append(d)

    if (x - 1, y) in valid_tiles: valid_actions.append('LEFT')
    if (x + 1, y) in valid_tiles: valid_actions.append('RIGHT')
    if (x, y - 1) in valid_tiles: valid_actions.append('UP')
    if (x, y + 1) in valid_tiles: valid_actions.append('DOWN')
    if (x, y) in valid_tiles: valid_actions.append('WAIT')
    if (bombs_left > 0) and ((x, y) not in getattr(self, "bomb_history", deque())):
        valid_actions.append('BOMB')

    self.logger.debug(f'Valid actions: {valid_actions}')

    action_ideas = ['UP', 'DOWN', 'LEFT', 'RIGHT']
    shuffle(action_ideas)

    cols = range(1, arena.shape[0] - 1)
    rows = range(1, arena.shape[0] - 1)
    dead_ends = [(xx, yy) for xx in cols for yy in rows if (arena[xx, yy] == 0)
                 and ([arena[xx + 1, yy], arena[xx - 1, yy], arena[xx, yy + 1], arena[xx, yy - 1]].count(0) == 1)]

    # NOTE: 원본 expert.py는 crates를 arena==1 로 둠(그대로 유지)
    crates = [(xx, yy) for xx in cols for yy in rows if (arena[xx, yy] == 1)]

    targets = list(coins) + dead_ends + crates
    if self.ignore_others_timer <= 0 or (len(crates) + len(coins) == 0):
        targets.extend(others)

    targets = [targets[i] for i in range(len(targets)) if targets[i] not in bomb_xys]

    free_space = arena == 0
    if self.ignore_others_timer > 0:
        for o in others:
            free_space[o] = False

    d = look_for_targets(free_space, (x, y), targets, self.logger)
    if d == (x, y - 1): action_ideas.append('UP')
    if d == (x, y + 1): action_ideas.append('DOWN')
    if d == (x - 1, y): action_ideas.append('LEFT')
    if d == (x + 1, y): action_ideas.append('RIGHT')
    if d is None:
        self.logger.debug('All targets gone, nothing to do anymore')
        action_ideas.append('WAIT')

    if (x, y) in dead_ends:
        action_ideas.append('BOMB')
    if len(others) > 0:
        if (min(abs(xy[0] - x) + abs(xy[1] - y) for xy in others)) <= 1:
            action_ideas.append('BOMB')
    if d == (x, y) and ([arena[x + 1, y], arena[x - 1, y], arena[x, y + 1], arena[x, y - 1]].count(1) > 0):
        action_ideas.append('BOMB')

    for (xb, yb), t in bombs:
        if (xb == x) and (abs(yb - y) < 4):
            if (yb > y): action_ideas.append('UP')
            if (yb < y): action_ideas.append('DOWN')
            action_ideas.append('LEFT')
            action_ideas.append('RIGHT')
        if (yb == y) and (abs(xb - x) < 4):
            if (xb > x): action_ideas.append('LEFT')
            if (xb < x): action_ideas.append('RIGHT')
            action_ideas.append('UP')
            action_ideas.append('DOWN')

    for (xb, yb), t in bombs:
        if xb == x and yb == y:
            action_ideas.extend(action_ideas[:4])

    while len(action_ideas) > 0:
        a = action_ideas.pop()
        if a in valid_actions:
            if a == 'BOMB':
                self.bomb_history.append((x, y))
            return a

    return 'WAIT'


# =========================
#   Endgame / Safety
# =========================
# def solve_endgame(self, game_state):
#     """적이 모두 죽고 팀원만 남았는지 확인 후 역할 분담"""
#     others = game_state['others']

#     enemies_alive = False
#     teammates = []
#     for agent in others:
#         name = agent[0]
#         if TEAMMATE_NAME not in name:
#             enemies_alive = True
#             break
#         else:
#             teammates.append(agent)

#     if enemies_alive or len(teammates) == 0:
#         return None

#     my_pos = game_state['self'][3]
#     mate_pos = teammates[0][3]

#     # (좌표 비교로 역할 고정) - 원본 로직 유지
#     if my_pos > mate_pos:
#         return 'WAIT'
#     else:
#         return get_killer_action(self, game_state, my_pos, mate_pos)

def solve_endgame(self, game_state):
    """적이 모두 죽고 우리 팀만 남았을 때: _0은 WAIT, _1은 killer"""
    my_name = game_state['self'][0]
    others = game_state['others']

    # base name: moohani_1_0 -> moohani_1
    def base_name(name: str) -> str:
        parts = name.rsplit('_', 1)
        if len(parts) == 2 and parts[1].isdigit():
            return parts[0]
        return name

    my_base = base_name(my_name)

    teammates = []
    enemies_alive = False

    for agent in others:
        name = agent[0]
        if base_name(name) == my_base:
            teammates.append(agent)
        else:
            enemies_alive = True
            break

    # 적이 남아있거나(2대2 등), 팀원이 없으면 endgame 아님
    if enemies_alive or len(teammates) == 0:
        return None

    mate_name = teammates[0][0]
    my_pos = game_state['self'][3]
    mate_pos = teammates[0][3]

    # ✅ 역할 고정: _0은 희생(정지), 그 외(_1)는 집행자
    if my_name.endswith("_0"):
        return "WAIT"
    else:
        # mate를 타겟으로 집행
        return get_killer_action(self, game_state, my_pos, mate_pos)




def get_killer_action(self, game_state, my_pos, target_pos):
    """집행자 로직: 위험하면 도망 -> 기회되면 폭탄 -> 아니면 추적"""
    if check_danger(game_state, my_pos):
        return get_escape_move(game_state, my_pos)

    dist = abs(my_pos[0] - target_pos[0]) + abs(my_pos[1] - target_pos[1])
    if dist <= 1 and game_state['self'][2]:
        return 'BOMB'

    return get_chase_move(game_state, my_pos, target_pos)


def is_safe_action(action, game_state):
    """오직 자살 방지(즉시 위험)만 수행"""
    x, y = game_state['self'][3]

    dx, dy = 0, 0
    if action == 'UP': dy = -1
    elif action == 'DOWN': dy = 1
    elif action == 'LEFT': dx = -1
    elif action == 'RIGHT': dx = 1

    nx, ny = x + dx, y + dy

    if not (0 <= nx < 17 and 0 <= ny < 17):
        return False

    if action != 'BOMB' and game_state['field'][nx, ny] != 0:
        return False

    if game_state['explosion_map'][nx, ny] > 0:
        return False

    for (bx, by), t in game_state['bombs']:
        if t <= 1 and (nx, ny) == (bx, by):
            return False

    return True


def check_danger(game_state, pos):
    """현재 위치가 폭발 위험이 있는지 확인"""
    x, y = pos
    if game_state['explosion_map'][x, y] > 0:
        return True
    for (bx, by), t in game_state['bombs']:
        if bx == x and abs(by - y) <= 3:
            return True
        if by == y and abs(bx - x) <= 3:
            return True
    return False


def get_escape_move(game_state, my_pos):
    """BFS로 가장 가까운 안전지대 찾기"""
    field = game_state['field']
    bombs = game_state['bombs']

    danger_zone = set()
    for (bx, by), t in bombs:
        danger_zone.add((bx, by))
        for i in range(1, 4):
            if 0 <= bx + i < 17: danger_zone.add((bx + i, by))
            if 0 <= bx - i < 17: danger_zone.add((bx - i, by))
            if 0 <= by + i < 17: danger_zone.add((bx, by + i))
            if 0 <= by - i < 17: danger_zone.add((bx, by - i))

    queue = deque([(my_pos, [])])
    visited = {my_pos}

    while queue:
        (curr_x, curr_y), path = queue.popleft()

        if game_state['explosion_map'][curr_x, curr_y] == 0 and (curr_x, curr_y) not in danger_zone:
            if path:
                return path[0]

        if len(path) > 5:
            continue

        for dx, dy, action in [(0, -1, 'UP'), (0, 1, 'DOWN'), (-1, 0, 'LEFT'), (1, 0, 'RIGHT')]:
            nx, ny = curr_x + dx, curr_y + dy
            if 0 <= nx < 17 and 0 <= ny < 17:
                is_bomb = any((bx, by) == (nx, ny) for (bx, by), t in bombs)
                if field[nx, ny] == 0 and not is_bomb and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append(((nx, ny), path + [action]))

    return 'WAIT'


def get_chase_move(game_state, my_pos, target_pos):
    """타겟 추적 BFS"""
    field = game_state['field']
    bombs = [b[0] for b in game_state['bombs']]

    queue = deque([(my_pos, [])])
    visited = {my_pos}

    while queue:
        (curr_x, curr_y), path = queue.popleft()
        if (curr_x, curr_y) == target_pos:
            return path[0] if path else 'WAIT'

        for dx, dy, action in [(0, -1, 'UP'), (0, 1, 'DOWN'), (-1, 0, 'LEFT'), (1, 0, 'RIGHT')]:
            nx, ny = curr_x + dx, curr_y + dy
            if 0 <= nx < 17 and 0 <= ny < 17:
                if field[nx, ny] == 0 and (nx, ny) not in bombs and (nx, ny) not in visited:
                    if game_state['explosion_map'][nx, ny] == 0:
                        visited.add((nx, ny))
                        queue.append(((nx, ny), path + [action]))
    return 'WAIT'


# =========================
#   Agent lifecycle
# =========================
def setup(self):
    self.logger.info("Setting up agent...")

    # ✅ 학습/저장 완전 차단 플래그 (train.py에서 이거 보고 전부 return하도록 해둬야 함)
    self.freeze_training = FREEZE_TRAINING

    # Expert internal memory
    if USE_EXPERT:
        expert_setup(self)

    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self.logger.info(f"Using device: {self.device}")

    # ✅ epsilon이 setup_training에서 세팅되지 않을 수 있으니(=freeze) 여기서 기본값 보장
    #if not hasattr(self, "epsilon"):
        self.epsilon = DEFAULT_EPSILON
    #if not hasattr(self, "epsilon_decay"):
        self.epsilon_decay = EPSILON_DECAY_PER_ROUND
    #if not hasattr(self, "min_epsilon"):
        self.min_epsilon = MIN_EPSILON

    # ✅ ckpt 우선 로드 (있으면)
    if os.path.isfile(CKPT_PATH):
        self.logger.info(f"Loading checkpoint: {CKPT_PATH}")
        with open(CKPT_PATH, "rb") as f:
            self.model = torch.load(f, map_location=self.device, weights_only=False)
    else:
        self.logger.warning(f"No checkpoint found at '{CKPT_PATH}'. Creating new model.")
        self.model = DQN(input_channels=6).to(self.device)

    self.model.eval()

    # round 추적 (epsilon decay용)
    self._last_seen_round = None

    self.logger.info(
        f"FREEZE_TRAINING={self.freeze_training}, USE_EXPERT={USE_EXPERT}, "
        f"epsilon={self.epsilon:.4f} (self.train={getattr(self, 'train', None)})"
    )


def act(self, game_state: dict) -> str:
    # 0) Endgame 우선
    endgame_action = solve_endgame(self, game_state)
    if endgame_action is not None:
        self.logger.info(f"Endgame Mode: Performing {endgame_action}")
        return endgame_action

    # ✅ (옵션 A) epsilon decay를 "항상 동일하게" 적용 (train 여부 무관)
    # - "정말 완전 동일 퍼포먼스"가 목표면 옵션 B(고정)를 추천
    r = game_state.get("round", None)
    if r is not None and r != getattr(self, "_last_seen_round", None):
        self._last_seen_round = r
        if self.epsilon > self.min_epsilon:
            self.epsilon *= self.epsilon_decay

    # ✅ (옵션 B) epsilon을 고정하고 싶으면 위 decay 블록을 통째로 지우고 아래만 남겨:
    # self.epsilon = DEFAULT_EPSILON

    # 1) 상태 전처리
    features = state_to_features(game_state)
    features_tensor = torch.from_numpy(features).float().unsqueeze(0).to(self.device)

    # 2) 행동 선택: self.train과 무관하게 항상 동일 정책
    if random.random() < float(self.epsilon):
        # teacher forcing (expert)
        if USE_EXPERT:
            try:
                chosen_action = expert_act(self, game_state)
                if chosen_action is None:
                    chosen_action = random.choice(ACTIONS)
            except Exception:
                chosen_action = random.choice(ACTIONS)
        else:
            chosen_action = random.choice(ACTIONS)
    else:
        with torch.no_grad():
            self.model.eval()
            q_values = self.model(features_tensor)
            chosen_action = ACTIONS[int(torch.argmax(q_values).item())]

    # 3) Safety shield: 자살 방지(즉시 위험)만
    if not is_safe_action(chosen_action, game_state):
        safe_moves = [a for a in ['UP', 'DOWN', 'LEFT', 'RIGHT'] if is_safe_action(a, game_state)]
        chosen_action = random.choice(safe_moves) if safe_moves else 'WAIT'

    return chosen_action



# =========================
#   Features
# =========================
def state_to_features(game_state: dict) -> np.array:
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
    try:
        me_map[self_info[3]] = 1
    except Exception:
        pass
    channels.append(me_map)

    # 6. Others
    others_map = np.zeros_like(field)
    for _, _, _, (x, y) in others:
        others_map[x, y] = 1
    channels.append(others_map)

    return np.stack(channels)
