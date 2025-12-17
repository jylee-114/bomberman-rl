import pickle
import random
import numpy as np
from collections import namedtuple, deque
from typing import List
import torch
import torch.optim as optim
import torch.nn.functional as F

import events as e
from .callbacks import state_to_features, ACTIONS

# === Hyperparameters ===
TRANSITION_HISTORY_SIZE = 10000  # Experience Replay Buffer Size
BATCH_SIZE = 64
GAMMA = 0.99
LEARNING_RATE = 0.0005


def _frozen(self) -> bool:
    """callbacks.py에서 self.freeze_training=True로 켜면 학습/저장 모두 중단"""
    return bool(getattr(self, "freeze_training", False))


def setup_training(self):
    """학습 초기화"""
    if _frozen(self):
        
        self.logger.info("[FREEZE] setup_training skipped (no learning, no saving).")
        return

    self.transitions = deque(maxlen=TRANSITION_HISTORY_SIZE)

    # 탐험 확률
    self.epsilon = 1.0
    self.epsilon_decay = 0.9995
    self.min_epsilon = 0.05

    # 모델 & 옵티마이저 연결
    if self.model:
        self.model.train()
        self.optimizer = optim.Adam(self.model.parameters(), lr=LEARNING_RATE)

    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self.logger.info("Training setup complete.")


def game_events_occurred(self, old_game_state, self_action, new_game_state, events: List[str]):
    """매 스텝 학습 데이터 저장 및 학습"""
    if _frozen(self):
        return

    if old_game_state is None or self_action is None:
        return

    # 1. Transition 생성
    old_features = state_to_features(old_game_state)
    new_features = state_to_features(new_game_state)
    reward = reward_from_events(self, events)

    try:
        action_idx = ACTIONS.index(self_action)
        self.transitions.append((old_features, action_idx, new_features, reward))
    except ValueError:
        return

    # 2. 학습 수행 (배치가 찼을 때)
    if len(self.transitions) > BATCH_SIZE:
        train_step(self)


def end_of_round(self, last_game_state, last_action, events: List[str]):
    """라운드 종료 시 최종 학습 및 모델 저장"""
    if _frozen(self):
        
        self.logger.info("[FREEZE] end_of_round skipped (no checkpoint update).")
        return

    # 마지막 상태 저장 (Next State = None)
    old_features = state_to_features(last_game_state)
    reward = reward_from_events(self, events)

    try:
        action_idx = ACTIONS.index(last_action)
        self.transitions.append((old_features, action_idx, None, reward))
    except:
        pass

    # 마지막 학습
    train_step(self)

    # Epsilon 감쇠
    if self.epsilon > self.min_epsilon:
        self.epsilon *= self.epsilon_decay

    # 모델 저장
    with open("my-saved-model.pt", "wb") as file:
        torch.save(self.model, file)

    self.logger.info(f"Round ended. Epsilon: {self.epsilon:.4f}, Reward: {reward}")


def train_step(self):
    """DQN 학습 (Mini-batch Update)"""
    if _frozen(self):
        return

    # 안전장치: setup_training이 돌아가야 optimizer/transitions가 생김
    if not hasattr(self, "transitions") or len(self.transitions) < BATCH_SIZE:
        return
    if not hasattr(self, "optimizer"):
        return

    batch = random.sample(self.transitions, BATCH_SIZE)
    states, actions, next_states, rewards = zip(*batch)

    states_t = torch.tensor(np.array(states), dtype=torch.float32).to(self.device)
    actions_t = torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(self.device)
    rewards_t = torch.tensor(rewards, dtype=torch.float32).to(self.device)

    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, next_states)), dtype=torch.bool).to(self.device)
    non_final_next_states_list = [s for s in next_states if s is not None]

    next_q_values = torch.zeros(BATCH_SIZE).to(self.device)

    if len(non_final_next_states_list) > 0:
        non_final_next_states = torch.tensor(np.array(non_final_next_states_list), dtype=torch.float32).to(self.device)
        with torch.no_grad():
            next_q_values[non_final_mask] = self.model(non_final_next_states).max(1)[0]

    expected_q_values = rewards_t + (GAMMA * next_q_values)

    self.model.train()
    current_q_values = self.model(states_t).gather(1, actions_t)

    loss = F.smooth_l1_loss(current_q_values.squeeze(), expected_q_values)

    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()


def reward_from_events(self, events: List[str]) -> int:
    """
    보상 함수 (Reward Shaping)
    Task 1 (Coin) 및 생존 우선
    """
    game_rewards = {
        e.COIN_COLLECTED: 100,
        e.KILLED_OPPONENT: 500,
        e.GOT_KILLED: -500,
        e.KILLED_SELF: -500,
        e.WAITED: -0.5,
        e.INVALID_ACTION: -5,
        e.CRATE_DESTROYED: 10,
        e.BOMB_DROPPED: 1,
        e.MOVED_LEFT: -0.1,
        e.MOVED_RIGHT: -0.1,
        e.MOVED_UP: -0.1,
        e.MOVED_DOWN: -0.1,
    }

    reward_sum = 0
    for event in events:
        if event in game_rewards:
            reward_sum += game_rewards[event]

    return reward_sum
