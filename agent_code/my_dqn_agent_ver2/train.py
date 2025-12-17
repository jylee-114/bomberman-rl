# my_dqn_agent_ver2/train.py

import random
from collections import namedtuple, deque
from typing import List
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F

import events as e
from .model import DQN
from .features import state_to_channels

TRANSITION_HISTORY_SIZE = 100000
BATCH_SIZE = 64
GAMMA = 0.99
LEARNING_RATE = 0.0001

Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))

# my_dqn_agent_ver2/train.py 상단 근처에 추가
def manhattan(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def nearest_coin_dist(game_state):
    coins = game_state.get('coins', [])
    if not coins:
        return None
    x, y = game_state['self'][3]
    return min(manhattan((x, y), c) for c in coins)

def coin_shaping_reward(old_state, new_state):
    # 코인이 없으면 shaping 없음
    d_old = nearest_coin_dist(old_state)
    d_new = nearest_coin_dist(new_state)
    if d_old is None or d_new is None:
        return 0.0

    # "코인이 충분히 가까울 때"만 shaping (멀면 노이즈)
    if d_old > 6:
        return 0.0

    # 거리 1 줄이면 +, 늘리면 -
    # 값이 너무 크면 코인에 미쳐 날뛰니 작게 시작
    k = 3.0
    return k * (d_old - d_new)  # 가까워지면 양수

def setup_training(self):
    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    self.epsilon = 1.0
    self.epsilon_decay = 0.9995 # 천천히 감소
    self.min_epsilon = 0.05
    
    self.policy_net = self.model
    self.target_net = DQN(17, 17, 6).to(self.device)
    self.target_net.load_state_dict(self.policy_net.state_dict())
    self.target_net.eval()
    
    self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
    self.memory = deque(maxlen=TRANSITION_HISTORY_SIZE)

def game_events_occurred(self, old_game_state, self_action, new_game_state, events: List[str]):
    if old_game_state is None or self_action is None:
        return

    reward = reward_from_events(self, events)
    
    # 코인 거리 shaping 추가
    if new_game_state is not None:
        reward += coin_shaping_reward(old_game_state, new_game_state)
    
    action_idx = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'BOMB', 'WAIT'].index(self_action)
    old_state = torch.tensor(state_to_channels(old_game_state)).float()
    
    if new_game_state:
        new_state = torch.tensor(state_to_channels(new_game_state)).float()
    else:
        new_state = None

    self.memory.append(Transition(old_state, torch.tensor([action_idx]), new_state, torch.tensor([reward])))
    
    optimize_model(self)

def end_of_round(self, last_game_state, last_action, events: List[str]):
    game_events_occurred(self, last_game_state, last_action, None, events)
    
    # ★ 에러 수정 완료: last_game_state 사용
    if last_game_state['round'] % 10 == 0:
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.logger.info(f"Target Net Updated. Round: {last_game_state['round']}")
    
    torch.save(self.policy_net.state_dict(), "my_model.pt")
    self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

def reward_from_events(self, events: List[str]) -> int:
    game_rewards = {
        e.COIN_COLLECTED: 100,
        e.KILLED_OPPONENT: 600,  # 적 처치 (승리 조건)
        
        # ★ 가혹한 페널티 적용
        e.KILLED_SELF: -600,     # 자살 = 적 처치 점수만큼 감점
        e.GOT_KILLED: -200,      # 죽음
        e.INVALID_ACTION: -50,   # 멍청한 행동 금지
        
        e.WAITED: -5,
        e.BOMB_DROPPED: 5,
        e.CRATE_DESTROYED: 20
    }
    
    reward_sum = 0
    for event in events:
        if event in game_rewards:
            reward_sum += game_rewards[event]
    return reward_sum

def optimize_model(self):
    if len(self.memory) < BATCH_SIZE:
        return

    transitions = random.sample(self.memory, BATCH_SIZE)
    # 배치 처리를 위해 데이터 정리
    batch = Transition(*zip(*transitions))

    # None이 아닌 next_state들만 골라냄 (게임 끝난 상태 제외)
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), device=self.device, dtype=torch.bool)
    
    # ★ 수정된 부분: .to(self.device) 추가!
    # 기존에는 CPU에 있어서 에러가 났습니다. GPU로 옮겨줘야 합니다.
    non_final_next_states = torch.cat([s for s in batch.next_state if s is not None]).to(self.device).view(-1, 6, 17, 17)
    
    # 나머지 배치들도 GPU로 이동
    state_batch = torch.cat(batch.state).to(self.device).view(-1, 6, 17, 17)
    action_batch = torch.cat(batch.action).to(self.device).view(-1, 1)
    reward_batch = torch.cat(batch.reward).to(self.device)

    # 1. Q(s_t, a) 계산
    state_action_values = self.policy_net(state_batch).gather(1, action_batch)

    # 2. V(s_{t+1}) 계산
    next_state_values = torch.zeros(BATCH_SIZE, device=self.device)
    
    # 여기서 에러가 났었습니다 (이제 non_final_next_states가 GPU에 있으므로 해결됨)
    next_state_values[non_final_mask] = self.target_net(non_final_next_states).max(1)[0].detach()

    # 3. 기대 Q값 계산
    expected_state_action_values = reward_batch + (next_state_values * GAMMA)

    # 4. Loss 계산 및 업데이트
    loss = F.smooth_l1_loss(state_action_values, expected_state_action_values.unsqueeze(1))
    
    self.optimizer.zero_grad()
    loss.backward()
    
    for param in self.policy_net.parameters():
        param.grad.data.clamp_(-1, 1)
        
    self.optimizer.step()