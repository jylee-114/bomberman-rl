import os
import numpy as np
from collections import deque
from typing import List

import torch
import torch.nn as nn
import torch.optim as optim

import events as e
from .callbacks import (
    state_to_features_cached, ACTIONS, ACTION_TO_INDEX,
    is_in_danger, count_crates_in_range, count_enemies_in_range,
    get_danger_zone
)
from . import expert

# ---------------------------------------------------------------------
# Custom Events Definition
# ---------------------------------------------------------------------
MOVED_TOWARDS_COIN = "MOVED_TOWARDS_COIN"
MOVED_AWAY_FROM_COIN = "MOVED_AWAY_FROM_COIN"
MOVED_TOWARDS_CRATE = "MOVED_TOWARDS_CRATE"
MOVED_TOWARDS_ENEMY = "MOVED_TOWARDS_ENEMY"
MOVED_TOWARDS_SAFETY = "MOVED_TOWARDS_SAFETY"

ESCAPED_DANGER = "ESCAPED_DANGER"
ENTERED_DANGER = "ENTERED_DANGER"
WAITED_IN_DANGER = "WAITED_IN_DANGER"

USEFUL_BOMB = "USEFUL_BOMB"
ATTACK_BOMB = "ATTACK_BOMB" # 공격형 폭탄
USELESS_BOMB = "USELESS_BOMB"
MOVED_LIKE_EXPERT = "MOVED_LIKE_EXPERT"

# ---------------------------------------------------------------------
# Helpers (Optimized BFS)
# ---------------------------------------------------------------------
def get_min_dist_to_targets(field, start, targets, bomb_pos_list=None):
    if not targets: return float('inf')
    if start in targets: return 0
    if bomb_pos_list is None: bomb_pos_list = []
    
    targets_set = set(targets)
    queue = deque([(start, 0)])
    visited = set([start])
    
    while queue:
        (cx, cy), dist = queue.popleft()
        if dist > 15: break
        
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < field.shape[0] and 0 <= ny < field.shape[1]:
                if (nx, ny) not in visited:
                    if field[nx, ny] == 0 and (nx, ny) not in bomb_pos_list:
                        if (nx, ny) in targets_set: return dist + 1
                        visited.add((nx, ny))
                        queue.append(((nx, ny), dist + 1))
    return float('inf')

def get_nearest_safe_tile_dist(field, start, bombs, explosion_map):
    danger_map = np.zeros_like(field, dtype=bool)
    danger_map |= (explosion_map > 0)
    for (bx, by), t in bombs:
        danger_map[bx, by] = True
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            for i in range(1, 4):
                nx, ny = bx + dx*i, by + dy*i
                if 0 <= nx < field.shape[0] and 0 <= ny < field.shape[1]:
                    if field[nx, ny] == -1: break
                    danger_map[nx, ny] = True
                    if field[nx, ny] == 1: break
                else: break
    if not danger_map[start]: return 0
    
    queue = deque([(start, 0)])
    visited = set([start])
    
    while queue:
        (cx, cy), dist = queue.popleft()
        if dist > 6: break
        
        if not danger_map[cx, cy]: return dist
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < field.shape[0] and 0 <= ny < field.shape[1]:
                if (nx, ny) not in visited:
                    if field[nx, ny] == 0:
                        visited.add((nx, ny))
                        queue.append(((nx, ny), dist + 1))
    return float('inf')

# ---------------------------------------------------------------------
# Logger & Memory
# ---------------------------------------------------------------------
class TrainingLogger:
    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        self.filepath = os.path.join(log_dir, "ppo_history.npz")
        self.episodes, self.rewards, self.scores = [], [], []
        self.steps, self.coins, self.kills = [], [], []
        self.deaths, self.losses = [], []
        if os.path.isfile(self.filepath):
            try:
                data = np.load(self.filepath)
                self.episodes = data['episodes'].tolist()
                self.rewards = data['rewards'].tolist()
                self.scores = data['scores'].tolist()
                self.steps = data['steps'].tolist()
                self.coins = data['coins'].tolist()
                self.kills = data['kills'].tolist()
                self.deaths = data['deaths'].tolist()
                self.losses = data['losses'].tolist()
                print(f"Loaded logs: {len(self.episodes)} episodes.")
            except: pass
    def log(self, ep, reward, score, steps, coins, kills, deaths, loss):
        self.episodes.append(ep)
        self.rewards.append(reward)
        self.scores.append(score)
        self.steps.append(steps)
        self.coins.append(coins)
        self.kills.append(kills)
        self.deaths.append(deaths)
        self.losses.append(loss)
    def save(self):
        np.savez(self.filepath, episodes=np.array(self.episodes), rewards=np.array(self.rewards),
                 scores=np.array(self.scores), steps=np.array(self.steps), coins=np.array(self.coins),
                 kills=np.array(self.kills), deaths=np.array(self.deaths), losses=np.array(self.losses))
    def get_avg(self, n=100):
        if len(self.rewards) >= n: return np.mean(self.rewards[-n:]), np.mean(self.scores[-n:])
        return 0, 0
    def get_last_episode_num(self):
        return self.episodes[-1] if self.episodes else 0

class PPOMemory:
    def __init__(self): self.clear()
    def store(self, state, action, reward, value, log_prob, done):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
    def clear(self):
        self.states, self.actions, self.rewards = [], [], []
        self.values, self.log_probs, self.dones = [], [], []
    def get(self):
        return (self.states, self.actions, self.rewards, self.values, self.log_probs, self.dones)
    def __len__(self): return len(self.states)

# ---------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------
def setup_training(self):
    self.logger.info("Setting up PPO (Killer Instinct)")
    expert.setup(self)
    self.training_logger = TrainingLogger(self.log_dir)
    self.optimizer = optim.Adam(self.model.parameters(), lr=1e-4)
    self.memory = PPOMemory()
    self.gamma = 0.99
    self.gae_lambda = 0.95
    self.clip_epsilon = 0.2
    self.entropy_coef = 0.02
    self.value_coef = 0.5
    self.ppo_epochs = 4
    self.mini_batch_size = 64
    self.update_interval = 256
    self.steps_collected = 0
    self.episode_reward = 0
    self.episode_coins = 0
    self.episode_kills = 0
    self.episode_deaths = 0
    self.episode_steps = 0
    self.last_loss = 0
    self.episode = self.training_logger.get_last_episode_num()
    model_file = os.path.join(os.path.dirname(__file__), "ppo_model.pt")
    if os.path.isfile(model_file):
        try:
            checkpoint = torch.load(model_file, map_location=self.device)
            if isinstance(checkpoint, dict) and 'optimizer_state_dict' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        except: pass

# ---------------------------------------------------------------------
# Runtime Logic
# ---------------------------------------------------------------------
def game_events_occurred(self, old_state, action, new_state, events):
    if old_state is None: return
    expert_action = expert.act(self, old_state)
    if expert_action is None: expert_action = 'WAIT'
    if expert_action == action: events.append(MOVED_LIKE_EXPERT)
    
    danger_set = get_danger_zone(old_state['field'], old_state['bombs'], old_state['explosion_map'])
    features = state_to_features_cached(old_state, danger_set)
    
    custom_events = get_custom_events(self, old_state, new_state, action)
    events.extend(custom_events)
    
    reward = compute_reward(events, self.episode)
    self.episode_reward += reward
    self.episode_steps += 1
    
    if e.COIN_COLLECTED in events: self.episode_coins += 1
    if e.KILLED_OPPONENT in events: self.episode_kills += 1
    if e.KILLED_SELF in events or e.GOT_KILLED in events: self.episode_deaths += 1
    
    if hasattr(self, "current_log_prob"):
        action_idx = ACTION_TO_INDEX.get(action, 4)
        value = self.current_value.item()
        log_prob = self.current_log_prob.item()
        self.memory.store(features, action_idx, reward, value, log_prob, False)
        self.steps_collected += 1
        
        if self.steps_collected >= self.update_interval:
            next_val = 0
            if new_state is not None:
                with torch.no_grad():
                    new_danger_set = get_danger_zone(new_state['field'], new_state['bombs'], new_state['explosion_map'])
                    new_features = state_to_features_cached(new_state, new_danger_set)
                    new_tensor = torch.FloatTensor(new_features).unsqueeze(0).to(self.device)
                    _, next_val_tensor = self.model(new_tensor)
                    next_val = next_val_tensor.item()
            self.last_loss = ppo_update(self, next_val)
            self.memory.clear()
            self.steps_collected = 0

def end_of_round(self, last_state, last_action, events):
    if last_state:
        danger_set = get_danger_zone(last_state['field'], last_state['bombs'], last_state['explosion_map'])
        features = state_to_features_cached(last_state, danger_set)
        
        reward = compute_reward(events, self.episode)
        self.episode_reward += reward
        if e.COIN_COLLECTED in events: self.episode_coins += 1
        if e.KILLED_OPPONENT in events: self.episode_kills += 1
        if e.KILLED_SELF in events or e.GOT_KILLED in events: self.episode_deaths += 1
        
        if hasattr(self, "current_log_prob"):
            action_idx = ACTION_TO_INDEX.get(last_action, 4)
            value = self.current_value.item()
            log_prob = self.current_log_prob.item()
            self.memory.store(features, action_idx, reward, value, log_prob, True)
    
    self.episode += 1
    score = last_state["self"][1] if last_state else 0
    self.training_logger.log(self.episode, self.episode_reward, score, self.episode_steps,
                             self.episode_coins, self.episode_kills, self.episode_deaths, self.last_loss)
    self.logger.info(f"Ep {self.episode}: R={self.episode_reward:.1f}, Score={score}, Coins={self.episode_coins}, Kills={self.episode_kills}")
    
    if self.episode % 100 == 0:
        self.training_logger.save()
        save_model(self)
        avg_r, avg_s = self.training_logger.get_avg(100)
        self.logger.info(f"=== Last 100 avg: Reward={avg_r:.2f}, Score={avg_s:.2f} ===")
    
    self.episode_reward = 0
    self.episode_coins = 0
    self.episode_kills = 0
    self.episode_deaths = 0
    self.episode_steps = 0

# ---------------------------------------------------------------------
# 보상 함수 (Killer Incentive)
# ---------------------------------------------------------------------
def compute_reward(events: List[str], current_episode: int) -> float:
    start_expert_reward = 1.5
    decay_episodes = 5000
    expert_reward = max(0, start_expert_reward - (current_episode / decay_episodes) * start_expert_reward)

    rewards = {
        # 보상 (적 처치 강화)
        e.KILLED_OPPONENT: 300.0,
        e.COIN_COLLECTED: 50.0,
        e.CRATE_DESTROYED: 50.0,
        
        # 유인 보상
        MOVED_TOWARDS_COIN: 14.0,     
        MOVED_TOWARDS_SAFETY: 3.0,   
        MOVED_TOWARDS_CRATE: 5.5,
        MOVED_TOWARDS_ENEMY: 10.0, # 적 추적 점수 상향
        
        # 처벌
        e.KILLED_SELF: -100.0,
        e.GOT_KILLED: -100.0,
        
        # 행동
        ATTACK_BOMB: 10.0, # 공격형 폭탄 설치
        USEFUL_BOMB: 7.0,
        USELESS_BOMB: -3.0,
        e.INVALID_ACTION: -1.0,
        e.WAITED: -0.2,
        
        MOVED_AWAY_FROM_COIN: -2.5,
        MOVED_LIKE_EXPERT: expert_reward,
    }
    return sum(rewards.get(ev, 0) for ev in events)

def get_custom_events(self, old_state, new_state, action):
    events = []
    if old_state is None or new_state is None: return events
    old_pos = old_state["self"][3]
    new_pos = new_state["self"][3]
    old_bombs = [b[0] for b in old_state['bombs']]
    
    old_danger = is_in_danger(old_pos[0], old_pos[1], old_state["bombs"], old_state["explosion_map"], old_state["field"])
    new_danger = is_in_danger(new_pos[0], new_pos[1], new_state["bombs"], new_state["explosion_map"], new_state["field"])
    
    # 1. 위기 관리
    if old_danger:
        old_safe_dist = get_nearest_safe_tile_dist(old_state['field'], old_pos, old_state['bombs'], old_state['explosion_map'])
        new_safe_dist = get_nearest_safe_tile_dist(new_state['field'], new_pos, new_state['bombs'], new_state['explosion_map'])
        if new_safe_dist < old_safe_dist: events.append(MOVED_TOWARDS_SAFETY)
        if not new_danger: events.append(ESCAPED_DANGER)
        elif action == "WAIT": events.append(WAITED_IN_DANGER)
    elif not old_danger and new_danger:
        events.append(ENTERED_DANGER)

    # 2. 코인 추적
    if old_state["coins"] and new_state["coins"]:
        old_dist = get_min_dist_to_targets(old_state['field'], old_pos, old_state['coins'], old_bombs)
        if new_pos in old_state['coins']: new_dist = 0
        else: new_dist = get_min_dist_to_targets(new_state['field'], new_pos, new_state['coins'], old_bombs)
        
        if old_dist == float('inf') and new_dist != float('inf'): events.append(MOVED_TOWARDS_COIN)
        elif new_dist < old_dist: events.append(MOVED_TOWARDS_COIN)
        elif new_dist > old_dist and action not in ["BOMB", "WAIT"]: events.append(MOVED_AWAY_FROM_COIN)
    
    # 3. 상자 추적
    old_crates = [tuple(c) for c in np.argwhere(old_state['field'] == 1)]
    new_crates = [tuple(c) for c in np.argwhere(new_state['field'] == 1)]
    if old_crates and new_crates:
        old_dist_crate = get_min_dist_to_targets(old_state['field'], old_pos, old_crates, old_bombs)
        new_dist_crate = get_min_dist_to_targets(new_state['field'], new_pos, new_crates, old_bombs)
        if old_dist_crate != float('inf') and new_dist_crate < old_dist_crate:
            events.append(MOVED_TOWARDS_CRATE)

    # 4. 적 추적
    old_enemies = [o[3] for o in old_state['others']]
    new_enemies = [o[3] for o in new_state['others']]
    if old_enemies and new_enemies:
        old_dist_enemy = get_min_dist_to_targets(old_state['field'], old_pos, old_enemies, old_bombs)
        new_dist_enemy = get_min_dist_to_targets(new_state['field'], new_pos, new_enemies, old_bombs)
        if old_dist_enemy != float('inf') and new_dist_enemy < old_dist_enemy:
            events.append(MOVED_TOWARDS_ENEMY)

    # 5. 폭탄 효율성
    if action == "BOMB":
        crates = count_crates_in_range(old_pos[0], old_pos[1], old_state["field"])
        enemies = count_enemies_in_range(old_pos[0], old_pos[1], old_state["field"], old_state["others"])
        # 적을 겨냥했으면 특별 보상
        if enemies > 0: events.append(ATTACK_BOMB)
        elif crates > 0: events.append(USEFUL_BOMB)
        else: events.append(USELESS_BOMB)
        
    return events


def ppo_update(self, next_val=0):
    states, actions, rewards, values, old_log_probs, dones = self.memory.get()
    if len(states) < self.mini_batch_size: return 0
    states = torch.FloatTensor(np.array(states)).to(self.device)
    actions = torch.LongTensor(actions).to(self.device)
    old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
    advantages, returns = compute_gae(rewards, values, dones, self.gamma, self.gae_lambda, next_val)
    advantages = torch.FloatTensor(advantages).to(self.device)
    returns = torch.FloatTensor(returns).to(self.device)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    total_loss, n_updates = 0, 0
    for _ in range(self.ppo_epochs):
        indices = np.random.permutation(len(states))
        for start in range(0, len(states), self.mini_batch_size):
            idx = indices[start:start+self.mini_batch_size]
            new_log_probs, state_values, entropy = self.model.evaluate(states[idx], actions[idx])
            ratio = torch.exp(new_log_probs - old_log_probs[idx])
            surr1 = ratio * advantages[idx]
            surr2 = torch.clamp(ratio, 1-self.clip_epsilon, 1+self.clip_epsilon) * advantages[idx]
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = nn.MSELoss()(state_values, returns[idx])
            loss = actor_loss + self.value_coef * critic_loss + self.entropy_coef * (-entropy.mean())
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
            self.optimizer.step()
            total_loss += loss.item()
            n_updates += 1
    return total_loss / n_updates if n_updates > 0 else 0

def compute_gae(rewards, values, dones, gamma, gae_lambda, next_val):
    advantages, returns = [], []
    gae = 0
    for i in reversed(range(len(rewards))):
        next_value = next_val if i == len(rewards) - 1 else values[i+1]
        delta = rewards[i] + gamma * next_value * (1-dones[i]) - values[i]
        gae = delta + gamma * gae_lambda * (1-dones[i]) * gae
        advantages.insert(0, gae)
        returns.insert(0, gae + values[i])
    return advantages, returns

def save_model(self):
    model_file = os.path.join(os.path.dirname(__file__), "ppo_model.pt")
    checkpoint = {
        'model_state_dict': self.model.state_dict(),
        'optimizer_state_dict': self.optimizer.state_dict(),
    }
    torch.save(checkpoint, model_file)
    self.logger.info(f"Checkpoint saved to {model_file}")