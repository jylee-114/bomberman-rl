# agent_code/ppo_agent/train.py
import os
import time
import csv
from collections import deque

import torch
import torch.optim as optim
from torch.distributions import Categorical

import events as e
from .ppo_model import state_to_tensor


# ============================
# Paths
# ============================
PARAM_DIR = "network_parameters"
MODEL_PATH = os.path.join(PARAM_DIR, "ppo_agent.pt")           # eval용 가중치
CKPT_PATH  = os.path.join(PARAM_DIR, "ppo_checkpoint.pt")      # resume용(모델+옵티+카운터+MA)
LOG_DIR = "logs"
CSV_PATH = os.path.join(LOG_DIR, "train_metrics.csv")


# ============================
# PPO Hyperparameters
# ============================
GAMMA = 0.99
LAMBDA = 0.95
CLIP_EPS = 0.2
LR = 3e-4
ENTROPY_COEF = 0.03
VALUE_COEF = 0.5
PPO_EPOCHS = 4
MAX_GRAD_NORM = 0.5

# ✅ minibatch rollout
ROLLOUT_STEPS = 256

# anti-stall shaping
STEP_PENALTY = 0.003
WAIT_PENALTY = 0.02
DIST_SHAPING_COEF = 0.02


# ============================
# Oscillation / Camping shaping (NEW)
# ============================
# ---- oscillation (진동) ----
OSC_WINDOW = 20
OSC_BACKTRACK_RATIO_TH = 0.55   # A->B->A 형태가 윈도우에서 충분히 많으면
OSC_OPPOSITE_RATIO_TH  = 0.45   # LEFT<->RIGHT / UP<->DOWN 반대이동 연속 비율
OSC_PENALTY = 0.03              # 진동 판정 시 step마다 추가 패널티

_OPPOSITE = {"LEFT": "RIGHT", "RIGHT": "LEFT", "UP": "DOWN", "DOWN": "UP"}

# ---- corner camping + no progress (구석 + 진전없음) ----
CAMP_WINDOW = 20
CORNER_RADIUS = 2               # 코너 주변 맨해튼 반경
CAMP_CORNER_RATIO_TH = 0.70     # 20턴 중 70% 이상 구석이면 후보
CAMP_PROGRESS_RATIO_TH = 0.20   # 20턴 중 거리 감소가 20% 미만이면 "진전 없음"
CAMP_PENALTY = 0.03             # 캠핑+진전없음 판정 시 step마다 패널티


# ============================
# Buffer
# ============================
class RolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.states = []
        self.actions = []
        self.logps = []
        self.rewards = []
        self.values = []
        self.dones = []

    def __len__(self):
        return len(self.rewards)

    def add(self, state, action, logp, reward, value, done):
        self.states.append(state)
        self.actions.append(int(action))
        self.logps.append(float(logp))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.dones.append(bool(done))

    def as_tensors(self, device):
        states = torch.cat(self.states).to(device)  # (T,C,17,17)
        actions = torch.tensor(self.actions, device=device, dtype=torch.long)
        old_logps = torch.tensor(self.logps, device=device, dtype=torch.float32)
        rewards = torch.tensor(self.rewards, device=device, dtype=torch.float32)
        values = torch.tensor(self.values, device=device, dtype=torch.float32)
        dones = torch.tensor(self.dones, device=device, dtype=torch.float32)
        return states, actions, old_logps, rewards, values, dones


# ============================
# Stats
# ============================
class TrainStats:
    def __init__(self, window=100):
        self.window = window
        self.ma_buffer = deque(maxlen=window)
        self._prepare_csv()
        self.reset_episode()

    def _prepare_csv(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        if not os.path.exists(CSV_PATH):
            with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "timestamp", "episode",
                    "steps", "return",
                    "coins", "crates", "kills",
                    "survived",
                    "killed_self", "got_killed",
                    "invalid_actions",
                    "bombs_dropped",
                    "move_ratio", "wait_ratio",
                    "final_score",
                    "policy_loss", "value_loss", "entropy",
                    f"ma{self.window}_return"
                ])

    def reset_episode(self):
        self.steps = 0
        self.ep_return = 0.0
        self.coins = 0
        self.crates = 0
        self.kills = 0
        self.survived = 0
        self.killed_self = 0
        self.got_killed = 0
        self.invalid_actions = 0
        self.bombs_dropped = 0
        self.moves = 0
        self.waits = 0

    def update(self, events, reward):
        self.steps += 1
        self.ep_return += float(reward)

        if e.COIN_COLLECTED in events: self.coins += 1
        if e.CRATE_DESTROYED in events: self.crates += 1
        if e.KILLED_OPPONENT in events: self.kills += 1
        if e.SURVIVED_ROUND in events: self.survived += 1

        if e.KILLED_SELF in events: self.killed_self += 1
        if e.GOT_KILLED in events: self.got_killed += 1
        if e.INVALID_ACTION in events: self.invalid_actions += 1

        if e.BOMB_DROPPED in events: self.bombs_dropped += 1

        moved = any(ev in events for ev in [e.MOVED_LEFT, e.MOVED_RIGHT, e.MOVED_UP, e.MOVED_DOWN])
        if moved: self.moves += 1
        if e.WAITED in events: self.waits += 1

    def finish_episode(self, episode, final_score, losses, logger):
        self.ma_buffer.append(self.ep_return)
        ma_return = sum(self.ma_buffer) / len(self.ma_buffer)

        move_ratio = self.moves / max(1, self.steps)
        wait_ratio = self.waits / max(1, self.steps)

        row = [
            int(time.time()), int(episode),
            int(self.steps), round(self.ep_return, 3),
            int(self.coins), int(self.crates), int(self.kills),
            int(self.survived),
            int(self.killed_self), int(self.got_killed),
            int(self.invalid_actions),
            int(self.bombs_dropped),
            round(move_ratio, 3), round(wait_ratio, 3),
            "" if final_score is None else int(final_score),
            round(float(losses.get("policy_loss", 0.0)), 4),
            round(float(losses.get("value_loss", 0.0)), 4),
            round(float(losses.get("entropy", 0.0)), 4),
            round(ma_return, 3),
        ]

        with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

        logger.info(
            f"[Ep {episode}] R={self.ep_return:.2f} | coins={self.coins} crates={self.crates} kills={self.kills} | "
            f"suicide={self.killed_self} invalid={self.invalid_actions} | move={move_ratio:.2f} wait={wait_ratio:.2f} | "
            f"entropy={float(losses.get('entropy', 0.0)):.3f} MA{self.window}={ma_return:.2f}"
        )

        self.reset_episode()


# ============================
# Reward + shaping
# ============================
def reward_from_events(events):
    r = 0.0
    if e.COIN_COLLECTED in events: r += 1.0
    if e.CRATE_DESTROYED in events: r += 0.2
    if e.KILLED_OPPONENT in events: r += 5.0

    if e.INVALID_ACTION in events: r -= 0.2
    if e.KILLED_SELF in events: r -= 5.0
    if e.GOT_KILLED in events: r -= 5.0

    # survival bonus OFF (정지 강화 가능)
    # if e.SURVIVED_ROUND in events: r += 1.0

    r -= STEP_PENALTY
    if e.WAITED in events:
        r -= WAIT_PENALTY

    return r


def _manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _nearest_distance(pos, targets):
    if not targets:
        return None
    return min(_manhattan(pos, t) for t in targets)


def _targets_from_state(game_state):
    """
    '진전 없음' 판정을 위해, 현재 목표(코인 우선, 없으면 상자)를 뽑아온다.
    """
    if game_state is None:
        return []
    try:
        coins = list(game_state.get("coins", []))
        field = game_state["field"]
        crates = [(x, y) for x in range(17) for y in range(17) if field[x, y] == 1]
        return coins if len(coins) > 0 else crates
    except Exception:
        return []


def distance_shaping(old_state, new_state):
    if old_state is None or new_state is None:
        return 0.0
    try:
        old_pos = old_state["self"][3]
        new_pos = new_state["self"][3]

        targets = _targets_from_state(new_state)
        if len(targets) == 0:
            return 0.0

        d_old = _nearest_distance(old_pos, targets)
        d_new = _nearest_distance(new_pos, targets)
        if d_old is None or d_new is None:
            return 0.0

        return DIST_SHAPING_COEF * float(d_old - d_new)
    except Exception:
        return 0.0


# ============================
# Oscillation / Camping shaping (NEW)
# ============================
def oscillation_window_penalty(self, old_game_state, self_action, new_game_state) -> float:
    """
    최근 OSC_WINDOW 턴에서 "지속 진동"이면 패널티.
    - backtrack: A->B->A 패턴
    - opposite: 반대 방향 연속 이동
    """
    if old_game_state is None or new_game_state is None:
        return 0.0

    try:
        new_pos = new_game_state["self"][3]
    except Exception:
        return 0.0

    # 버퍼 초기화
    if not hasattr(self, "pos_hist"):
        self.pos_hist = deque(maxlen=OSC_WINDOW + 1)
    if not hasattr(self, "act_hist"):
        self.act_hist = deque(maxlen=OSC_WINDOW)

    self.pos_hist.append(new_pos)
    self.act_hist.append(self_action)

    if len(self.act_hist) < OSC_WINDOW or len(self.pos_hist) < OSC_WINDOW + 1:
        return 0.0

    ph = list(self.pos_hist)  # length W+1
    backtracks = 0
    for i in range(2, len(ph)):
        if ph[i] == ph[i - 2]:
            backtracks += 1
    backtrack_ratio = backtracks / max(1, (len(ph) - 2))

    ah = list(self.act_hist)  # length W
    opposites = 0
    for i in range(1, len(ah)):
        if ah[i - 1] in _OPPOSITE and _OPPOSITE[ah[i - 1]] == ah[i]:
            opposites += 1
    opposite_ratio = opposites / max(1, (len(ah) - 1))

    if backtrack_ratio >= OSC_BACKTRACK_RATIO_TH or opposite_ratio >= OSC_OPPOSITE_RATIO_TH:
        return -OSC_PENALTY
    return 0.0


def _is_corner(pos, size=17, r=2) -> bool:
    x, y = pos
    corners = [(0, 0), (0, size - 1), (size - 1, 0), (size - 1, size - 1)]
    return any(abs(x - cx) + abs(y - cy) <= r for cx, cy in corners)


def camping_no_progress_penalty(self, game_state) -> float:
    """
    구석에 오래 머무르면서(target 코인/상자) '거리 감소' 진전이 거의 없으면 패널티.
    - corner_ratio >= CAMP_CORNER_RATIO_TH
    - progress_ratio < CAMP_PROGRESS_RATIO_TH  (최근거리 감소 step 비율)
    """
    if game_state is None:
        return 0.0

    try:
        pos = game_state["self"][3]
    except Exception:
        return 0.0

    # 버퍼 초기화
    if not hasattr(self, "corner_hist"):
        self.corner_hist = deque(maxlen=CAMP_WINDOW)
    if not hasattr(self, "dist_hist"):
        self.dist_hist = deque(maxlen=CAMP_WINDOW)

    # 현재 목표 거리 계산(코인 우선, 없으면 상자)
    targets = _targets_from_state(game_state)
    d = None
    if targets:
        d = _nearest_distance(pos, targets)

    self.corner_hist.append(1 if _is_corner(pos, size=17, r=CORNER_RADIUS) else 0)
    # targets 없으면 d=None -> 진전 판정에서 "진전 없음"으로 과하게 때리지 않도록 그냥 패널티 0 처리
    self.dist_hist.append(d)

    if len(self.corner_hist) < CAMP_WINDOW or len(self.dist_hist) < CAMP_WINDOW:
        return 0.0

    # targets 자체가 없으면(코인도 상자도 거의 없거나 계산 실패) 이 패널티는 끄는 편이 안전
    if all(v is None for v in self.dist_hist):
        return 0.0

    corner_ratio = sum(self.corner_hist) / CAMP_WINDOW
    if corner_ratio < CAMP_CORNER_RATIO_TH:
        return 0.0

    # progress_ratio: 연속 step에서 거리 감소한 비율
    dh = list(self.dist_hist)
    dec = 0
    valid_pairs = 0
    for i in range(1, len(dh)):
        if dh[i] is None or dh[i - 1] is None:
            continue
        valid_pairs += 1
        if dh[i] < dh[i - 1]:
            dec += 1

    if valid_pairs == 0:
        return 0.0

    progress_ratio = dec / valid_pairs

    if progress_ratio < CAMP_PROGRESS_RATIO_TH:
        return -CAMP_PENALTY
    return 0.0


# ============================
# Safe save helper (NEW - don't crash game thread)
# ============================
def _safe_torch_save(obj, path, logger=None, retries=3, delay=0.05):
    """
    OneDrive/Windows에서 파일 잠김/권한 문제로 torch.save가 자주 실패할 수 있어서,
    실패해도 학습이 터지지 않게 보호.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    last_err = None
    for k in range(retries):
        try:
            torch.save(obj, path)
            return True
        except Exception as ex:
            last_err = ex
            if logger:
                logger.warning(f"Save failed ({k+1}/{retries}) -> {path} | {type(ex).__name__}: {ex}")
            time.sleep(delay)
    if logger:
        logger.error(f"Save ultimately failed -> {path} | {type(last_err).__name__}: {last_err}")
    return False


# ============================
# Setup training
# ============================
def setup_training(self):
    os.makedirs(PARAM_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    self.policy.train()
    self.optimizer = optim.Adam(self.policy.parameters(), lr=LR)

    self.buffer = RolloutBuffer()
    self.stats = TrainStats(window=100)

    self.episode_idx = 0
    self.last_transition = None

    self.last_losses = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

    # ✅ history buffers for shaping
    self.pos_hist = deque(maxlen=OSC_WINDOW + 1)
    self.act_hist = deque(maxlen=OSC_WINDOW)
    self.corner_hist = deque(maxlen=CAMP_WINDOW)
    self.dist_hist = deque(maxlen=CAMP_WINDOW)

    # resume
    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, map_location=self.device)
        try:
            self.policy.load_state_dict(ckpt["model"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.episode_idx = int(ckpt.get("episode_idx", -1)) + 1

            ma_list = ckpt.get("ma_buffer", [])
            self.stats.ma_buffer = deque(ma_list, maxlen=self.stats.window)

            self.logger.info(f"Resumed from checkpoint: {CKPT_PATH} (episode={self.episode_idx})")
        except Exception as ex:
            self.logger.error(f"Failed to resume checkpoint, starting fresh. Error: {ex}")
            self.episode_idx = 0
    else:
        self.logger.info("No checkpoint found. Starting new training.")


# ============================
# PPO update (with bootstrap)
# ============================
def _ppo_update(self, bootstrap_value: float):
    if len(self.buffer) == 0:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

    states, actions, old_logps, rewards, values, dones = self.buffer.as_tensors(self.device)

    # GAE with bootstrap for last state
    advantages = torch.zeros_like(rewards)
    returns = torch.zeros_like(rewards)

    gae = 0.0
    next_value = float(bootstrap_value)

    for t in reversed(range(len(rewards))):
        nonterminal = 1.0 - float(dones[t].item())
        delta = float(rewards[t].item()) + GAMMA * next_value * nonterminal - float(values[t].item())
        gae = delta + GAMMA * LAMBDA * nonterminal * gae
        advantages[t] = gae
        returns[t] = gae + float(values[t].item())
        next_value = float(values[t].item())

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    last_policy_loss = 0.0
    last_value_loss = 0.0
    last_entropy = 0.0

    for _ in range(PPO_EPOCHS):
        logits, value = self.policy(states)
        dist = Categorical(logits=logits)

        logps = dist.log_prob(actions)
        entropy = dist.entropy().mean()

        ratio = torch.exp(logps - old_logps)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * advantages

        policy_loss = -torch.min(surr1, surr2).mean()
        value_loss = (returns - value.squeeze(-1)).pow(2).mean()

        loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), MAX_GRAD_NORM)
        self.optimizer.step()

        last_policy_loss = float(policy_loss.item())
        last_value_loss = float(value_loss.item())
        last_entropy = float(entropy.item())

    return {
        "policy_loss": round(last_policy_loss, 4),
        "value_loss": round(last_value_loss, 4),
        "entropy": round(last_entropy, 4),
    }


def _value_of_state(self, game_state) -> float:
    if game_state is None:
        return 0.0
    with torch.no_grad():
        obs = state_to_tensor(game_state, self.device)
        _, v = self.policy(obs)
        return float(v.squeeze(-1).item())


# ============================
# Step callback (minibatch update)
# ============================
def game_events_occurred(self, old_game_state, self_action, new_game_state, events):
    if self.last_transition is None:
        return

    # base reward + distance shaping
    r = reward_from_events(events) + distance_shaping(old_game_state, new_game_state)

    # ✅ oscillation penalty (20턴 지속 진동)
    r += oscillation_window_penalty(self, old_game_state, self_action, new_game_state)

    # ✅ corner + no-progress camping penalty (20턴 기준)
    r += camping_no_progress_penalty(self, new_game_state)

    self.stats.update(events, r)

    tr = self.last_transition
    self.buffer.add(tr["state"], tr["action"], tr["logp"], r, tr["value"], False)

    # ✅ minibatch update every ROLLOUT_STEPS steps (bootstrap with V(s_{t+1}))
    if len(self.buffer) >= ROLLOUT_STEPS:
        bootstrap_v = _value_of_state(self, new_game_state)
        self.last_losses = _ppo_update(self, bootstrap_value=bootstrap_v)
        self.buffer.clear()


# ============================
# End of round
# ============================
def end_of_round(self, last_game_state, last_action, events):
    # Add final transition (done=True)
    if self.last_transition is not None:
        r = reward_from_events(events)  # final step, shaping omitted
        self.stats.update(events, r)

        tr = self.last_transition
        self.buffer.add(tr["state"], tr["action"], tr["logp"], r, tr["value"], True)

    # Update leftover rollout (bootstrap=0 because terminal)
    self.last_losses = _ppo_update(self, bootstrap_value=0.0)

    # save weights (✅ safe)
    _safe_torch_save(self.policy.state_dict(), MODEL_PATH, logger=self.logger)

    # save checkpoint (resume) (✅ safe)
    ckpt = {
        "model": self.policy.state_dict(),
        "optimizer": self.optimizer.state_dict(),
        "episode_idx": int(self.episode_idx),
        "ma_buffer": list(self.stats.ma_buffer),
    }
    _safe_torch_save(ckpt, CKPT_PATH, logger=self.logger)

    final_score = None
    try:
        final_score = int(last_game_state["self"][1])
    except Exception:
        pass

    self.stats.finish_episode(self.episode_idx, final_score, self.last_losses, self.logger)

    # cleanup
    self.buffer.clear()
    self.last_transition = None
    self.episode_idx += 1

    # ✅ reset shaping histories per episode (패턴 오염 방지)
    if hasattr(self, "pos_hist"): self.pos_hist.clear()
    if hasattr(self, "act_hist"): self.act_hist.clear()
    if hasattr(self, "corner_hist"): self.corner_hist.clear()
    if hasattr(self, "dist_hist"): self.dist_hist.clear()
