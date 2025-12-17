import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from random import shuffle

ACTIONS = ['UP', 'RIGHT', 'DOWN', 'LEFT', 'WAIT', 'BOMB']

# =========================
# Config
# =========================
USE_EXPERT = True

# --train 유무와 무관하게 동일한 퍼포먼스(동일 정책)로 만들기 위한 고정 확률
TEACHER_PROB = 0.97   

# 학습/저장/ckpt 업데이트 금지 (train.py에서 이거 보고 early-return 하도록)
FREEZE_TRAINING = True

CKPT_PATH = "my-saved-model.pt"

# endgame: 우리 둘만 남으면 _0이 희생(WAIT), _1이 집행
ENABLE_ENDGAME = True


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
    self.logger.info('Picking action according to rule set')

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

    action_ideas = ['UP', 'DOWN', 'LEFT', 'RIGHT']
    shuffle(action_ideas)

    cols = range(1, arena.shape[0] - 1)
    rows = range(1, arena.shape[0] - 1)
    dead_ends = [(xx, yy) for xx in cols for yy in rows if (arena[xx, yy] == 0)
                 and ([arena[xx + 1, yy], arena[xx - 1, yy], arena[xx, yy + 1], arena[xx, yy - 1]].count(0) == 1)]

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
def base_name(name: str) -> str:
    parts = name.rsplit('_', 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return name


# def solve_endgame(self, game_state):
#     """적이 모두 죽고 우리 팀만 남았을 때: _0은 WAIT(희생), _1은 집행"""
#     my_name = game_state['self'][0]
#     my_base = base_name(my_name)

#     others = game_state['others']
#     teammates = []
#     enemies_alive = False

#     for agent in others:
#         name = agent[0]
#         if base_name(name) == my_base:
#             teammates.append(agent)
#         else:
#             enemies_alive = True
#             break

#     if enemies_alive or len(teammates) == 0:
#         return None

#     mate_pos = teammates[0][3]
#     my_pos = game_state['self'][3]

#     if my_name.endswith("_0"):
#         return "WAIT"
#     return get_killer_action(self, game_state, my_pos, mate_pos)

def solve_endgame(self, game_state):
    """우리 팀만 남았을 때:
    (1) 자원(코인/상자) 남아있으면 _0 정지(위험 시 회피), _1 수확
    (2) 자원 다 먹으면 _1이 _0 집행
    """
    my_name = game_state['self'][0]
    others = game_state['others']
    field = game_state['field']
    coins = game_state.get('coins', [])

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

    # 적 남아있거나 팀원 없으면 endgame 아님
    if enemies_alive or len(teammates) == 0:
        # endgame 상태 초기화
        if hasattr(self, "endgame_phase"):
            self.endgame_phase = None
        return None

    mate_name = teammates[0][0]
    my_pos = game_state['self'][3]
    mate_pos = teammates[0][3]

    # 자원 남았는지: 코인 or 상자(field==1) 하나라도 남으면 collect
    crates_exist = bool(np.any(field == 1))
    coins_exist = len(coins) > 0
    resources_left = coins_exist or crates_exist

    # phase 상태 저장 (라운드 바뀌면 리셋)
    r = game_state.get("round", None)
    if getattr(self, "_endgame_round", None) != r:
        self._endgame_round = r
        self.endgame_phase = "collect"

    if resources_left:
        self.endgame_phase = "collect"
    else:
        self.endgame_phase = "execute"

    # ---------------------------
    # Phase 1: collect
    # ---------------------------
    if self.endgame_phase == "collect":
        if my_name.endswith("_0"):
            # ✅ _0: 정지. 단, 폭발 위험이면 최소 회피만
            if check_danger(game_state, my_pos):
                return get_escape_move(game_state, my_pos)
            return "WAIT"

        # _1: 자원 수확 (팀원은 타겟에서 제외되도록 강제)
        # expert_act 안에서 others를 타겟에 넣는 조건을 막기 위해 ignore_others_timer를 크게 유지
        self.ignore_others_timer = 999

        a = expert_act(self, game_state)

        # (선택) 너무 빠른 팀킬 방지: 수확 단계에서는 BOMB가 팀원을 바로 터뜨릴 상황이면 금지
        if a == "BOMB" and _mate_in_my_blast_line(game_state, my_pos, mate_pos):
            # 폭탄 대신 안전 이동/대기
            safe_moves = [m for m in ['UP', 'DOWN', 'LEFT', 'RIGHT', 'WAIT'] if is_safe_action(m, game_state)]
            return random.choice(safe_moves) if safe_moves else "WAIT"

        return a

    # ---------------------------
    # Phase 2: execute
    # ---------------------------
    if self.endgame_phase == "execute":
        if my_name.endswith("_0"):
            # 희생자는 가만히
            if check_danger(game_state, my_pos):
                return get_escape_move(game_state, my_pos)
            return "WAIT"
        else:
            # 집행자는 팀원 추적/폭탄
            return get_killer_action(self, game_state, my_pos, mate_pos)

    return None

def _mate_in_my_blast_line(game_state, my_pos, mate_pos) -> bool:
    """내 위치(my_pos)에 폭탄을 두면 mate_pos가 즉시 같은 라인(사거리 3)으로 맞는지 대략 체크
    - 벽(-1)이나 상자(1)가 중간에 있으면 폭발이 막히므로 안전 처리
    """
    field = game_state['field']
    x, y = my_pos
    mx, my = mate_pos

    # 같은 칸이면 당연히 위험
    if (x, y) == (mx, my):
        return True

    # 같은 행/열 아니면 안전
    if x != mx and y != my:
        return False

    # 거리 3 초과면 안전
    dist = abs(x - mx) + abs(y - my)
    if dist > 3:
        return False

    # 사이에 장애물(벽/상자) 있으면 폭발 차단
    if x == mx:
        step = 1 if my > y else -1
        for yy in range(y + step, my, step):
            if field[x, yy] != 0:
                return False
        return True
    else:  # y == my
        step = 1 if mx > x else -1
        for xx in range(x + step, mx, step):
            if field[xx, y] != 0:
                return False
        return True


def get_killer_action(self, game_state, my_pos, target_pos):
    if check_danger(game_state, my_pos):
        return get_escape_move(game_state, my_pos)

    dist = abs(my_pos[0] - target_pos[0]) + abs(my_pos[1] - target_pos[1])
    if dist <= 1 and game_state['self'][2]:
        return 'BOMB'

    return get_chase_move(game_state, my_pos, target_pos)


def is_safe_action(action, game_state):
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
#   Checkpoint loading (PyTorch 2.6 safe-ish)
# =========================
def _load_checkpoint(self):
    if not os.path.isfile(CKPT_PATH):
        self.logger.warning(f"No checkpoint found at '{CKPT_PATH}'. Using fresh random model.")
        self.model = DQN(input_channels=6).to(self.device)
        self.model.eval()
        return

    # 1) Try state_dict path (safe default)
    try:
        obj = torch.load(CKPT_PATH, map_location=self.device)  # weights_only default(True) ok for state_dict
        if isinstance(obj, dict) and any(k.startswith("conv") or k.startswith("fc") for k in obj.keys()):
            self.model = DQN(input_channels=6).to(self.device)
            self.model.load_state_dict(obj)
            self.model.eval()
            self.logger.info(f"Loaded state_dict checkpoint: {CKPT_PATH}")
            return
    except Exception:
        pass

    # 2) Fallback: full model object (requires weights_only=False; only safe if you trust the ckpt)
    try:
        # torch.serialization.safe_globals exists on newer torch
        if hasattr(torch, "serialization") and hasattr(torch.serialization, "safe_globals"):
            with torch.serialization.safe_globals([DQN]):
                obj = torch.load(CKPT_PATH, map_location=self.device, weights_only=False)
        else:
            obj = torch.load(CKPT_PATH, map_location=self.device, weights_only=False)

        if isinstance(obj, nn.Module):
            self.model = obj.to(self.device)
            self.model.eval()
            self.logger.info(f"Loaded full-model checkpoint (weights_only=False): {CKPT_PATH}")
            return

        # unknown format → fallback
        self.logger.warning(f"Unknown checkpoint format at '{CKPT_PATH}'. Using fresh random model.")
        self.model = DQN(input_channels=6).to(self.device)
        self.model.eval()
    except Exception as ex:
        self.logger.error(f"Failed to load checkpoint '{CKPT_PATH}': {ex}")
        self.model = DQN(input_channels=6).to(self.device)
        self.model.eval()


# =========================
#   Agent lifecycle
# =========================
def setup(self):
    self.logger.info("Setting up agent...")

    # 학습/저장 완전 차단 플래그 (train.py에서 이거 보고 early-return)
    self.freeze_training = FREEZE_TRAINING

    # --train 유무와 상관없이 동일 정책
    self.teacher_prob = float(TEACHER_PROB)

    if USE_EXPERT:
        expert_setup(self)

    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self.logger.info(f"Using device: {self.device}")

    _load_checkpoint(self)

    self.logger.info(
        f"Policy fixed: teacher_prob={self.teacher_prob:.3f} (ignores --train), "
        f"FREEZE_TRAINING={self.freeze_training}"
    )


def act(self, game_state: dict) -> str:
    # 0) Endgame role split
    if ENABLE_ENDGAME:
        endgame_action = solve_endgame(self, game_state)
        if endgame_action is not None:
            return endgame_action

    # 1) features
    features = state_to_features(game_state)
    features_tensor = torch.from_numpy(features).float().unsqueeze(0).to(self.device)

    # 2) Fixed policy: teacher forcing ignores self.train completely
    chosen_action = 'WAIT'
    use_teacher = USE_EXPERT and (random.random() < float(getattr(self, "teacher_prob", 0.0)))

    if use_teacher:
        try:
            chosen_action = expert_act(self, game_state)
            if chosen_action is None:
                chosen_action = random.choice(ACTIONS)
        except Exception:
            chosen_action = random.choice(ACTIONS)
    else:
        with torch.no_grad():
            self.model.eval()
            q_values = self.model(features_tensor)
            chosen_action = ACTIONS[int(torch.argmax(q_values).item())]

    # 3) Safety: suicide shield only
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

    # NOTE: 아래는 "네가 쓰던 버전" 그대로 유지 (학습 때랑 달라지면 퍼포먼스 변동 생김)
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
