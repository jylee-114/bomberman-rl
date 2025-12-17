# import os
# import pickle
# import random
# from .q_learning import COIN, CRATE
# import numpy as np

# def setup(self):
#     """
#     Setup your code. This is called once when loading each agent.
#     Make sure that you prepare everything such that act(...) can be called.

#     When in training mode, the separate `setup_training` in train.py is called
#     after this method. This separation allows you to share your trained agent
#     with other students, without revealing your training code.

#     In this example, our model is a set of probabilities over actions
#     that are is independent of the game state.

#     :param self: This object is passed to all callbacks and you can set arbitrary values.
#     """
#     #if self.train or not os.path.isfile("my-saved-model.pt"):
#     if not os.path.isfile("my-saved-crates-model.pt"):
#         self.logger.info("Setting up model from scratch.")
#         self.model = CRATE()
#     else:
#         self.logger.info("Loading model from saved state.")
#         with open("my-saved-crates-model.pt", "rb") as file:
#             self.model = pickle.load(file)
#     self.coin = False
#     self.crate = True
#     self.epsilon = 0
#     self.start_epsilon_decaying = 1
#     self.end_epsilon_decaying = 1000
#     self.epsilon_decay_value = self.epsilon / (self.end_epsilon_decaying - self.start_epsilon_decaying)
#     self.model.new_closest_coin_dist = 0


# def act(self, game_state: dict) -> str:
#     """
#     Your agent should parse the input, think, and take a decision.
#     When not in training mode, the maximum execution time for this method is 0.5s.

#     :param self: The same object that is passed to all of your callbacks.
#     :param game_state: The dictionary that describes everything on the board.
#     :return: The action to take as a string.
#     """
#     # todo Exploration vs exploitation
#     if self.train:
#         if random.uniform(0, 1) < self.epsilon:
#             self.logger.debug("Choosing action purely at random.")
#             # 80%: walk in any direction. 10% wait. 10% bomb.
#             return np.random.choice(self.model.actions, p=[.1, .1, .1, .1, .1, .5])
#         self.model.update()
#         self.logger.debug("Querying model for action.")
#         return self.model.actions[np.argmax(self.model.model[self.model.discrete_state_new])]
#     else:
#         if self.model.new_closest_coin_dist == 0:
#             with open("my-saved-crates-model.pt", "rb") as file:
#                 self.model = pickle.load(file)
#         else:
#             if len(self.model.discrete_state_old) == 3:
#                 if self.model.discrete_state_old[2] > 8:
#                     with open("my-saved-coins-model.pt", "rb") as file:
#                         self.model = pickle.load(file)
#         self.model.start_of_action(game_state)
#         self.model.update()
#         decision = self.model.actions[np.argmax(self.model.model[self.model.discrete_state_new])]
#         self.model.end_of_action()
#         return decision


# def state_to_features(game_state: dict) -> np.array:
#     """
#     *This is not a required function, but an idea to structure your code.*

#     Converts the game state to the input of your model, i.e.
#     a feature vector.

#     You can find out about the state of the game environment via game_state,
#     which is a dictionary. Consult 'get_state_for_agent' in environment.py to see
#     what it contains.

#     :param game_state:  A dictionary describing the current game board.
#     :return: np.array
#     """
#     # This is the dict before the game begins and after it ends
#     if game_state is None:
#         return None

#     # For example, you could construct several channels of equal shape, ...
#     channels = []
#     channels.append(...)
#     # concatenate them as a feature tensor (they must have the same shape), ...
#     stacked_channels = np.stack(channels)
#     # and return them as a vector
#     return stacked_channels.reshape(-1)

import numpy as np
import random
from collections import deque
from random import shuffle

ACTIONS = ['UP', 'RIGHT', 'DOWN', 'LEFT', 'WAIT', 'BOMB']
RULE_BASED_PROB = 0.8  # ★ 핵심: 80%

# =====================================================
# Setup
# =====================================================
def setup(self):
    self.bomb_history = deque([], 5)
    self.coordinate_history = deque([], 20)
    self.ignore_others_timer = 0
    self.current_round = 0


# =====================================================
# Main act
# =====================================================
def act(self, game_state: dict) -> str:
    # round reset
    if game_state["round"] != self.current_round:
        reset_self(self)
        self.current_round = game_state["round"]

    # 1️⃣ 80%: 룰 베이스
    if random.random() < RULE_BASED_PROB:
        action = rule_based_act(self, game_state)
        if is_safe(game_state, action):
            return action
        # 룰 베이스가 위험하면 학습 모델로 fallback

    # 2️⃣ 20% (or fallback): 학습 모델
    action = learned_act(self, game_state)
    if is_safe(game_state, action):
        return action

    # 3️⃣ 둘 다 위험하면 WAIT
    return 'WAIT'


# =====================================================
# Learned policy wrapper
# =====================================================
def learned_act(self, game_state):
    """
    학습된 모델이 행동을 반환하도록 래핑
    (너 모델 구조에 맞게 여기만 조정하면 됨)
    """
    try:
        # 예시 1: model.act(...)
        if hasattr(self.model, "act"):
            return self.model.act(game_state)

        # 예시 2: DQN 계열
        features = state_to_features(game_state)
        q = self.model(features)
        return ACTIONS[int(np.argmax(q))]

    except Exception:
        return random.choice(ACTIONS)


# =====================================================
# Rule-based core (거의 원본 유지)
# =====================================================
def rule_based_act(self, game_state):
    arena = game_state['field']
    _, _, bombs_left, (x, y) = game_state['self']
    bombs = game_state['bombs']
    bomb_xys = [xy for (xy, t) in bombs]
    others = [xy for (_, _, _, xy) in game_state['others']]
    coins = game_state['coins']

    bomb_map = np.ones(arena.shape) * 5
    for (bx, by), t in bombs:
        for i in range(-3, 4):
            if 0 <= bx+i < 17:
                bomb_map[bx+i, by] = min(bomb_map[bx+i, by], t)
            if 0 <= by+i < 17:
                bomb_map[bx, by+i] = min(bomb_map[bx, by+i], t)

    # loop detection
    if self.coordinate_history.count((x, y)) > 2:
        self.ignore_others_timer = 5
    else:
        self.ignore_others_timer -= 1
    self.coordinate_history.append((x, y))

    # valid actions
    valid_actions = []
    for dx, dy, a in [(-1,0,'LEFT'),(1,0,'RIGHT'),(0,-1,'UP'),(0,1,'DOWN')]:
        nx, ny = x+dx, y+dy
        if 0 <= nx < 17 and 0 <= ny < 17:
            if arena[nx, ny] == 0 and bomb_map[nx, ny] > 0:
                valid_actions.append(a)
    valid_actions.append('WAIT')
    if bombs_left > 0 and (x, y) not in self.bomb_history:
        valid_actions.append('BOMB')

    # targets
    crates = [(i,j) for i in range(1,16) for j in range(1,16) if arena[i,j] == 1]
    targets = coins + crates
    if self.ignore_others_timer <= 0:
        targets += others

    free_space = arena == 0
    d = look_for_targets(free_space, (x,y), targets)
    if d:
        dx, dy = d[0]-x, d[1]-y
        if dx == -1: valid_actions.insert(0,'LEFT')
        if dx == 1:  valid_actions.insert(0,'RIGHT')
        if dy == -1: valid_actions.insert(0,'UP')
        if dy == 1:  valid_actions.insert(0,'DOWN')

    for a in valid_actions:
        if a in ACTIONS:
            if a == 'BOMB':
                self.bomb_history.append((x,y))
            return a

    return 'WAIT'


# =====================================================
# Safety filter (최소한)
# =====================================================
def is_safe(game_state, action):
    x, y = game_state['self'][3]

    dx, dy = 0, 0
    if action == 'LEFT': dx = -1
    elif action == 'RIGHT': dx = 1
    elif action == 'UP': dy = -1
    elif action == 'DOWN': dy = 1

    nx, ny = x+dx, y+dy
    if not (0 <= nx < 17 and 0 <= ny < 17):
        return False
    if game_state['explosion_map'][nx, ny] > 0:
        return False

    for (bx, by), t in game_state['bombs']:
        if t <= 1 and ((nx == bx and abs(ny-by)<=3) or (ny==by and abs(nx-bx)<=3)):
            return False

    return True


# =====================================================
# Utils
# =====================================================
def reset_self(self):
    self.bomb_history.clear()
    self.coordinate_history.clear()
    self.ignore_others_timer = 0
