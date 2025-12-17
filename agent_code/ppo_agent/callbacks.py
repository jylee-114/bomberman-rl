# # agent_code/ppo_agent/callbacks.py
# import os
# from typing import Dict, Any, List, Tuple
# from collections import deque

# import numpy as np
# import torch
# from torch.distributions import Categorical

# from .ppo_model import state_to_tensor, PPOActorCritic
# from .train import setup_training, game_events_occurred, end_of_round  # ✅ train.py의 함수들을 연결

# ACTIONS = ["LEFT", "RIGHT", "UP", "DOWN", "WAIT", "BOMB"]
# PARAM_DIR = "network_parameters"
# MODEL_PATH = os.path.join(PARAM_DIR, "ppo_agent.pt")


# # ============================
# # Setup
# # ============================
# def setup(self):
#     os.makedirs(PARAM_DIR, exist_ok=True)

#     # CPU only
#     self.device = torch.device("cpu")
#     self.logger.info(f"Device: {self.device}")

#     # Policy init
#     self.policy = PPOActorCritic().to(self.device)

#     # (eval) load weights
#     if (not self.train) and os.path.exists(MODEL_PATH):
#         self.policy.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
#         self.policy.eval()
#         self.logger.info(f"Loaded model: {MODEL_PATH}")
#     else:
#         self.logger.info("Initialized PPO model (no weights loaded)")

#     self.last_transition = None

#     # ✅ train 모드면 train.py 쪽 학습 세팅까지 수행
#     if self.train:
#         setup_training(self)


# # ============================
# # Helpers for mask
# # ============================
# def _in_bounds(x: int, y: int, size: int = 17) -> bool:
#     return 0 <= x < size and 0 <= y < size


# def _build_bomb_map(field: np.ndarray, bombs: List[Tuple[Tuple[int, int], int]], power: int = 3) -> np.ndarray:
#     w, h = field.shape
#     bomb_map = np.ones((w, h), dtype=np.float32) * 5.0

#     for (bx, by), t in bombs:
#         bomb_map[bx, by] = min(bomb_map[bx, by], float(t))
#         for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
#             for k in range(1, power + 1):
#                 x = bx + dx * k
#                 y = by + dy * k
#                 if not _in_bounds(x, y, w):
#                     break
#                 if field[x, y] == -1:  # wall blocks blast
#                     break
#                 bomb_map[x, y] = min(bomb_map[x, y], float(t))
#     return bomb_map


# def _in_blast_line(field: np.ndarray, bomb_xy: Tuple[int, int], pos: Tuple[int, int], power: int = 3) -> bool:
#     bx, by = bomb_xy
#     x, y = pos

#     if x == bx:
#         step = 1 if y > by else -1
#         dist = abs(y - by)
#         if dist > power:
#             return False
#         yy = by + step
#         while yy != y + step:
#             if field[bx, yy] == -1:
#                 return False
#             yy += step
#         return True

#     if y == by:
#         step = 1 if x > bx else -1
#         dist = abs(x - bx)
#         if dist > power:
#             return False
#         xx = bx + step
#         while xx != x + step:
#             if field[xx, by] == -1:
#                 return False
#             xx += step
#         return True

#     return False


# def _would_survive_own_bomb(game_state: Dict[str, Any], max_steps: int = 4) -> bool:
#     field = game_state["field"]
#     explosion_map = game_state["explosion_map"]
#     bombs = list(game_state["bombs"])
#     bomb_xys = [xy for (xy, _) in bombs]
#     others = [st[3] for st in game_state["others"]]

#     _, _, bombs_left, (sx, sy) = game_state["self"]
#     start = (sx, sy)

#     if not bombs_left:
#         return False
#     if start in bomb_xys:
#         return False

#     bomb_map = _build_bomb_map(field, bombs)
#     my_bomb = start

#     def passable(p):
#         x, y = p
#         if not _in_bounds(x, y):
#             return False
#         if field[x, y] != 0:
#             return False
#         if (x, y) in others:
#             return False
#         if (x, y) in bomb_xys:
#             return False
#         if explosion_map[x, y] > 0:
#             return False
#         return True

#     def safe_tile(p):
#         x, y = p
#         if _in_blast_line(field, my_bomb, p, power=3):
#             return False
#         if bomb_map[x, y] <= 1:
#             return False
#         if explosion_map[x, y] > 0:
#             return False
#         return True

#     q = deque([(start, 0)])
#     seen = {start}

#     while q:
#         pos, d = q.popleft()
#         if d > max_steps:
#             continue

#         if pos != start and passable(pos) and safe_tile(pos):
#             return True

#         for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
#             np_ = (pos[0] + dx, pos[1] + dy)
#             if np_ not in seen and passable(np_):
#                 seen.add(np_)
#                 q.append((np_, d + 1))

#     return False


# def _valid_actions(game_state: Dict[str, Any]) -> List[bool]:
#     if game_state is None:
#         return [True] * len(ACTIONS)

#     field = game_state["field"]
#     explosion_map = game_state["explosion_map"]
#     bombs = list(game_state["bombs"])
#     bomb_xys = [xy for (xy, _) in bombs]
#     others = [st[3] for st in game_state["others"]]

#     _, _, bombs_left, (x, y) = game_state["self"]
#     bomb_map = _build_bomb_map(field, bombs)

#     directions = {
#         "LEFT": (x - 1, y),
#         "RIGHT": (x + 1, y),
#         "UP": (x, y - 1),
#         "DOWN": (x, y + 1),
#         "WAIT": (x, y),
#     }

#     valid = {a: False for a in ACTIONS}

#     for a, (nx, ny) in directions.items():
#         if not _in_bounds(nx, ny):
#             continue
#         if field[nx, ny] != 0:
#             continue
#         if explosion_map[nx, ny] > 0:
#             continue
#         if bomb_map[nx, ny] <= 0:
#             continue
#         if (nx, ny) in others:
#             continue
#         if (nx, ny) in bomb_xys:
#             continue
#         valid[a] = True

#     if bombs_left and (x, y) not in bomb_xys:
#         if _would_survive_own_bomb(game_state):
#             valid["BOMB"] = True

#     if not any(valid.values()):
#         valid["WAIT"] = True

#     return [bool(valid[a]) for a in ACTIONS]


# # ============================
# # Act
# # ============================
# def act(self, game_state: dict) -> str:
#     if game_state is None:
#         return np.random.choice(ACTIONS)

#     obs = state_to_tensor(game_state, self.device)

#     with torch.no_grad():
#         logits, value = self.policy(obs)     # logits:(1,6), value:(1,1) or (1,)
#         logits = logits.squeeze(0)           # (6,)

#         mask = _valid_actions(game_state)    # list[bool]
#         mask_t = torch.tensor(mask, dtype=torch.bool, device=self.device)
#         masked_logits = logits.clone()
#         masked_logits[~mask_t] = -1e9

#         dist = Categorical(logits=masked_logits)

#         if self.train:
#             action = dist.sample()           # ✅ PPO는 이걸로 탐험 충분
#         else:
#             action = torch.argmax(dist.probs, dim=-1)

#         logp = dist.log_prob(action)

#     # ✅ train.py가 기대하는 last_transition 스키마
#     self.last_transition = {
#         "state": obs.detach(),
#         "action": int(action.item()),
#         "logp": float(logp.item()),
#         "value": float(value.squeeze(-1).item()),
#         # (옵션) 디버깅용
#         "mask": mask_t.detach().cpu().numpy().astype(bool),
#     }

#     return ACTIONS[int(action.item())]


# # ============================
# # Wire train callbacks
# # ============================
# def game_events_occurred(self, old_game_state, self_action, new_game_state, events):
#     # train.py의 동일 이름 함수를 그대로 호출
#     return game_events_occurred.__globals__["game_events_occurred"](self, old_game_state, self_action, new_game_state, events)


# def end_of_round(self, last_game_state, last_action, events):
#     # train.py의 동일 이름 함수를 그대로 호출
#     return end_of_round.__globals__["end_of_round"](self, last_game_state, last_action, events)

# agent_code/ppo_agent/callbacks.py
import os
import random
from typing import Dict, Any, List, Tuple
from collections import deque
from random import shuffle

import numpy as np
import torch
from torch.distributions import Categorical

from .ppo_model import state_to_tensor, PPOActorCritic
from .train import setup_training, game_events_occurred, end_of_round  # ✅ train.py의 함수들을 연결

ACTIONS = ["LEFT", "RIGHT", "UP", "DOWN", "WAIT", "BOMB"]
PARAM_DIR = "network_parameters"
MODEL_PATH = os.path.join(PARAM_DIR, "ppo_agent.pt")

# ============================
# Hybrid settings (EVAL only)
# ============================
USE_RULE_HYBRID = True
RULE_PROB = 0.8  # ★ 80% rule_based, 20% PPO (only when self.train == False)


# ==========================================================
# Embedded rule_based_agent (teacher / heuristic policy)
# ==========================================================
def _rb_look_for_targets(free_space, start, targets, logger=None):
    """BFS to closest target (same as rule_based_agent)."""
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
        logger.debug(f"RB suitable target found at {best}")

    current = best
    while True:
        if parent_dict[current] == start:
            return current
        current = parent_dict[current]


def _rb_setup(self):
    """Initialize rule-based internal state."""
    self.rb_bomb_history = deque([], 5)
    self.rb_coordinate_history = deque([], 20)
    self.rb_ignore_others_timer = 0
    self.rb_current_round = 0


def _rb_reset(self):
    self.rb_bomb_history = deque([], 5)
    self.rb_coordinate_history = deque([], 20)
    self.rb_ignore_others_timer = 0


def _rb_act(self, game_state: Dict[str, Any]) -> str:
    """Rule-based action (same structure as rule_based_agent)."""
    if game_state["round"] != getattr(self, "rb_current_round", 0):
        _rb_reset(self)
        self.rb_current_round = game_state["round"]

    arena = game_state["field"]
    _, score, bombs_left, (x, y) = game_state["self"]
    bombs = game_state["bombs"]
    bomb_xys = [xy for (xy, t) in bombs]
    others = [xy for (n, s, b, xy) in game_state["others"]]
    coins = game_state["coins"]

    # bomb map (time to explosion)
    bomb_map = np.ones(arena.shape) * 5
    for (xb, yb), t in bombs:
        for (i, j) in [(xb + h, yb) for h in range(-3, 4)] + [(xb, yb + h) for h in range(-3, 4)]:
            if (0 < i < bomb_map.shape[0]) and (0 < j < bomb_map.shape[1]):
                bomb_map[i, j] = min(bomb_map[i, j], t)

    # loop detection
    if self.rb_coordinate_history.count((x, y)) > 2:
        self.rb_ignore_others_timer = 5
    else:
        self.rb_ignore_others_timer -= 1
    self.rb_coordinate_history.append((x, y))

    # valid tiles/actions (rule-based)
    directions = [(x, y), (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    valid_tiles, valid_actions = [], []
    for d in directions:
        if ((arena[d] == 0) and
                (game_state["explosion_map"][d] <= 1) and
                (bomb_map[d] > 0) and
                (not d in others) and
                (not d in bomb_xys)):
            valid_tiles.append(d)

    if (x - 1, y) in valid_tiles:
        valid_actions.append("LEFT")
    if (x + 1, y) in valid_tiles:
        valid_actions.append("RIGHT")
    if (x, y - 1) in valid_tiles:
        valid_actions.append("UP")
    if (x, y + 1) in valid_tiles:
        valid_actions.append("DOWN")
    if (x, y) in valid_tiles:
        valid_actions.append("WAIT")
    if (bombs_left > 0) and (x, y) not in self.rb_bomb_history:
        valid_actions.append("BOMB")

    # proposal queue
    action_ideas = ["UP", "DOWN", "LEFT", "RIGHT"]
    shuffle(action_ideas)

    # targets
    dead_ends = [(xx, yy) for xx in range(1, 16) for yy in range(1, 16) if (arena[xx, yy] == 0)
                 and ([arena[xx + 1, yy], arena[xx - 1, yy], arena[xx, yy + 1], arena[xx, yy - 1]].count(0) == 1)]
    crates = [(xx, yy) for xx in range(1, 16) for yy in range(1, 16) if (arena[xx, yy] == 1)]
    targets = list(coins) + dead_ends + crates

    if self.rb_ignore_others_timer <= 0 or (len(crates) + len(coins) == 0):
        targets.extend(others)

    # exclude bomb tiles
    targets = [t for t in targets if t not in bomb_xys]

    free_space = arena == 0
    if self.rb_ignore_others_timer > 0:
        for o in others:
            free_space[o] = False

    d = _rb_look_for_targets(free_space, (x, y), targets, getattr(self, "logger", None))
    if d == (x, y - 1):
        action_ideas.append("UP")
    if d == (x, y + 1):
        action_ideas.append("DOWN")
    if d == (x - 1, y):
        action_ideas.append("LEFT")
    if d == (x + 1, y):
        action_ideas.append("RIGHT")
    if d is None:
        action_ideas.append("WAIT")

    # bomb proposals
    if (x, y) in dead_ends:
        action_ideas.append("BOMB")
    if len(others) > 0:
        if (min(abs(xy[0] - x) + abs(xy[1] - y) for xy in others)) <= 1:
            action_ideas.append("BOMB")
    if d == (x, y) and ([arena[x + 1, y], arena[x - 1, y], arena[x, y + 1], arena[x, y - 1]].count(1) > 0):
        action_ideas.append("BOMB")

    # flee from bombs
    for (xb, yb), t in bombs:
        if (xb == x) and (abs(yb - y) < 4):
            if (yb > y):
                action_ideas.append("UP")
            if (yb < y):
                action_ideas.append("DOWN")
            action_ideas.append("LEFT")
            action_ideas.append("RIGHT")
        if (yb == y) and (abs(xb - x) < 4):
            if (xb > x):
                action_ideas.append("LEFT")
            if (xb < x):
                action_ideas.append("RIGHT")
            action_ideas.append("UP")
            action_ideas.append("DOWN")

    # if on bomb
    for (xb, yb), t in bombs:
        if xb == x and yb == y:
            action_ideas.extend(action_ideas[:4])

    # choose last valid proposal
    while len(action_ideas) > 0:
        a = action_ideas.pop()
        if a in valid_actions:
            if a == "BOMB":
                self.rb_bomb_history.append((x, y))
            return a

    return "WAIT"


# ============================
# Setup
# ============================
def setup(self):
    os.makedirs(PARAM_DIR, exist_ok=True)

    # CPU only
    self.device = torch.device("cpu")
    self.logger.info(f"Device: {self.device}")

    # Policy init
    self.policy = PPOActorCritic().to(self.device)

    # (eval) load weights
    if (not self.train) and os.path.exists(MODEL_PATH):
        self.policy.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
        self.policy.eval()
        self.logger.info(f"Loaded model: {MODEL_PATH}")
    else:
        self.logger.info("Initialized PPO model (no weights loaded)")

    self.last_transition = None

    # ✅ rule-based internal state
    if USE_RULE_HYBRID:
        _rb_setup(self)

    # ✅ train 모드면 train.py 쪽 학습 세팅까지 수행
    if self.train:
        setup_training(self)


# ============================
# Helpers for mask
# ============================
def _in_bounds(x: int, y: int, size: int = 17) -> bool:
    return 0 <= x < size and 0 <= y < size


def _build_bomb_map(field: np.ndarray, bombs: List[Tuple[Tuple[int, int], int]], power: int = 3) -> np.ndarray:
    w, h = field.shape
    bomb_map = np.ones((w, h), dtype=np.float32) * 5.0

    for (bx, by), t in bombs:
        bomb_map[bx, by] = min(bomb_map[bx, by], float(t))
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            for k in range(1, power + 1):
                x = bx + dx * k
                y = by + dy * k
                if not _in_bounds(x, y, w):
                    break
                if field[x, y] == -1:  # wall blocks blast
                    break
                bomb_map[x, y] = min(bomb_map[x, y], float(t))
    return bomb_map


def _in_blast_line(field: np.ndarray, bomb_xy: Tuple[int, int], pos: Tuple[int, int], power: int = 3) -> bool:
    bx, by = bomb_xy
    x, y = pos

    if x == bx:
        step = 1 if y > by else -1
        dist = abs(y - by)
        if dist > power:
            return False
        yy = by + step
        while yy != y + step:
            if field[bx, yy] == -1:
                return False
            yy += step
        return True

    if y == by:
        step = 1 if x > bx else -1
        dist = abs(x - bx)
        if dist > power:
            return False
        xx = bx + step
        while xx != x + step:
            if field[xx, by] == -1:
                return False
            xx += step
        return True

    return False


def _would_survive_own_bomb(game_state: Dict[str, Any], max_steps: int = 4) -> bool:
    field = game_state["field"]
    explosion_map = game_state["explosion_map"]
    bombs = list(game_state["bombs"])
    bomb_xys = [xy for (xy, _) in bombs]
    others = [st[3] for st in game_state["others"]]

    _, _, bombs_left, (sx, sy) = game_state["self"]
    start = (sx, sy)

    if not bombs_left:
        return False
    if start in bomb_xys:
        return False

    bomb_map = _build_bomb_map(field, bombs)
    my_bomb = start

    def passable(p):
        x, y = p
        if not _in_bounds(x, y):
            return False
        if field[x, y] != 0:
            return False
        if (x, y) in others:
            return False
        if (x, y) in bomb_xys:
            return False
        if explosion_map[x, y] > 0:
            return False
        return True

    def safe_tile(p):
        x, y = p
        if _in_blast_line(field, my_bomb, p, power=3):
            return False
        if bomb_map[x, y] <= 1:
            return False
        if explosion_map[x, y] > 0:
            return False
        return True

    q = deque([(start, 0)])
    seen = {start}

    while q:
        pos, d = q.popleft()
        if d > max_steps:
            continue

        if pos != start and passable(pos) and safe_tile(pos):
            return True

        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            np_ = (pos[0] + dx, pos[1] + dy)
            if np_ not in seen and passable(np_):
                seen.add(np_)
                q.append((np_, d + 1))

    return False


def _valid_actions(game_state: Dict[str, Any]) -> List[bool]:
    if game_state is None:
        return [True] * len(ACTIONS)

    field = game_state["field"]
    explosion_map = game_state["explosion_map"]
    bombs = list(game_state["bombs"])
    bomb_xys = [xy for (xy, _) in bombs]
    others = [st[3] for st in game_state["others"]]

    _, _, bombs_left, (x, y) = game_state["self"]
    bomb_map = _build_bomb_map(field, bombs)

    directions = {
        "LEFT": (x - 1, y),
        "RIGHT": (x + 1, y),
        "UP": (x, y - 1),
        "DOWN": (x, y + 1),
        "WAIT": (x, y),
    }

    valid = {a: False for a in ACTIONS}

    for a, (nx, ny) in directions.items():
        if not _in_bounds(nx, ny):
            continue
        if field[nx, ny] != 0:
            continue
        if explosion_map[nx, ny] > 0:
            continue
        if bomb_map[nx, ny] <= 0:
            continue
        if (nx, ny) in others:
            continue
        if (nx, ny) in bomb_xys:
            continue
        valid[a] = True

    if bombs_left and (x, y) not in bomb_xys:
        if _would_survive_own_bomb(game_state):
            valid["BOMB"] = True

    if not any(valid.values()):
        valid["WAIT"] = True

    return [bool(valid[a]) for a in ACTIONS]


# ============================
# Act
# ============================
def act(self, game_state: dict) -> str:
    if game_state is None:
        return np.random.choice(ACTIONS)

    # ✅ EVAL(경기)에서는 80% rule / 20% PPO
    # ✅ TRAIN에서는 off-policy 문제 때문에 섞지 않음
    if (not self.train) and USE_RULE_HYBRID and (random.random() < RULE_PROB):
        rb_a = _rb_act(self, game_state)
        mask = _valid_actions(game_state)
        try:
            if mask[ACTIONS.index(rb_a)]:
                return rb_a
        except Exception:
            pass
        # rb가 invalid면 PPO로 fallback

    obs = state_to_tensor(game_state, self.device)

    with torch.no_grad():
        logits, value = self.policy(obs)     # logits:(1,6), value:(1,1) or (1,)
        logits = logits.squeeze(0)           # (6,)

        mask = _valid_actions(game_state)    # list[bool]
        mask_t = torch.tensor(mask, dtype=torch.bool, device=self.device)
        masked_logits = logits.clone()
        masked_logits[~mask_t] = -1e9

        dist = Categorical(logits=masked_logits)

        if self.train:
            action = dist.sample()           # PPO 탐험
        else:
            action = torch.argmax(dist.probs, dim=-1)

        logp = dist.log_prob(action)

    # ✅ train.py가 기대하는 last_transition 스키마
    self.last_transition = {
        "state": obs.detach(),
        "action": int(action.item()),
        "logp": float(logp.item()),
        "value": float(value.squeeze(-1).item()),
        "mask": mask_t.detach().cpu().numpy().astype(bool),
    }

    return ACTIONS[int(action.item())]


# ============================
# Wire train callbacks
# ============================
def game_events_occurred(self, old_game_state, self_action, new_game_state, events):
    # train.py의 동일 이름 함수를 그대로 호출
    return game_events_occurred.__globals__["game_events_occurred"](self, old_game_state, self_action, new_game_state, events)


def end_of_round(self, last_game_state, last_action, events):
    # train.py의 동일 이름 함수를 그대로 호출
    return end_of_round.__globals__["end_of_round"](self, last_game_state, last_action, events)
