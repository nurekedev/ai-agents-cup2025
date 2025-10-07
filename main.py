# -*- coding: utf-8 -*-
"""
22×14 6v6 football – DQN (stable-baselines3)
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
import pygame
import sys
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env


# --------------------------- среда ---------------------------------
class MiniFootballEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"]}

    GRID_W, GRID_H = 22, 14
    PLAYERS = 6
    OFFSIDE_LINE = 9  # 0-based
    MAX_STEPS = 300
    OPP_GOALKEEPER_ID = 0

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        # 0-23 движения (4×6), 24 удар 1-го, 25/26 пас 1-го
        self.action_space = spaces.Discrete(27)
        low = np.array([0] * 21, dtype=np.int32)
        high = np.array([self.GRID_H - 1, self.GRID_W - 1, 1] * self.PLAYERS +
                        [self.GRID_H - 1, self.GRID_W - 1, 1], dtype=np.int32)
        self.observation_space = spaces.Box(low, high, dtype=np.int32)
        self._init_colors()
        self.screen = None
        self.reset()

    # ---------- цвета ----------
    def _init_colors(self):
        self.colors_own = [(0, 0, 200), (0, 200, 0), (200, 200, 0),
                           (0, 200, 200), (200, 0, 200), (200, 100, 0)]
        self.colors_opp = (200, 0, 0)
        self.bg = (34, 139, 34)
        self.line = (255, 255, 255)
        self.offside_col = (255, 255, 0)
        self.ball_col = (255, 255, 255)

    # ---------- старт ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # формация 3-2-1
        self.players = np.array([[4, 2], [7, 2], [10, 2],
                                 [5, 5], [9, 5],
                                 [7, 8]], dtype=int)
        self.opp = np.array([[4, 21], [7, 21], [10, 21],
                             [5, 18], [9, 18],
                             [7, 15]], dtype=int)

        # центр поля
        CENTER = np.array([self.GRID_H // 2, self.GRID_W // 2])
        self.ball = CENTER.copy()
        self.ball_id = -1                      # никто не владеет
        self._resolve_ball_owner()             # найдём владельца в центре
        self.steps = 0
        self.goals = 0

        if self.render_mode == "human":
            self._pygame_init()
            self._draw()
            pygame.display.flip()
        return self._obs(), {}

    # ---------- observation ----------
    def _obs(self):
        p_flat = []
        for i in range(self.PLAYERS):
            p_flat.extend([self.players[i, 0], self.players[i, 1],
                           int(i == self.ball_id)])
        off = int(self._any_offside())
        return np.array(p_flat + [self.ball[0], self.ball[1], off], dtype=np.int32)

    def _any_offside(self):
        ahead = self.players[:, 1] > self.OFFSIDE_LINE
        ab = self.players[:, 1] > self.ball[1]
        return np.any(ahead & ab)

    # ---------- границы ----------
    def _inside(self, pos):
        r, c = pos
        return 0 <= r < self.GRID_H and 0 <= c < self.GRID_W

    # ---------- шаг ----------
    def step(self, action):
        self.steps += 1
        reward, done = 0, False
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        # движения 0-23 (control individual players)
        if action < 24:
            pid = action // 4
            m = action % 4
            new = self.players[pid] + moves[m]
            if self._inside(new):
                self.players[pid] = new
                if self.ball_id == pid:
                    self.ball = new.copy()

        # удар 1-го игрока
        elif action == 24:
            if self.ball_id == 0:
                reward, done = self._shoot(0, +1)

        # пас 1-го (low / high)
        elif action in (25, 26):
            if self.ball_id == 0:
                acc = 0.9 if action == 25 else 0.6
                reward, done = self._pass(0, acc)

        # Автоматическое движение игроков вашей команды без мяча
        self._ai_team_movement()

        # логика противника
        self._opp_policy()

        if self.steps > self.MAX_STEPS:
            done = True
            reward -= 1

        return self._obs(), reward, done, False, {}

    # ---------- автоматическое движение игроков команды ----------
    def _ai_team_movement(self):
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        for i, player in enumerate(self.players):
            # Skip the player who has the ball (they're controlled by actions)
            if i == self.ball_id:
                continue

            # Simple AI: move towards the ball or support positions
            dist_to_ball = abs(player[0] - self.ball[0]) + abs(player[1] - self.ball[1])

            # If too far from ball, move closer
            if dist_to_ball > 3:
                dr = np.sign(self.ball[0] - player[0])
                dc = np.sign(self.ball[1] - player[1])

                # Try to move towards ball
                if random.random() < 0.6:  # 60% chance to move towards ball
                    if dr != 0 and abs(self.ball[0] - player[0]) > 1:
                        new_pos = player.copy()
                        new_pos[0] += int(dr)
                        if self._inside(new_pos):
                            # Check collision with teammates
                            if not any(
                                    np.all(new_pos == teammate) for j, teammate in enumerate(self.players) if j != i):
                                self.players[i] = new_pos
                    elif dc != 0 and abs(self.ball[1] - player[1]) > 1:
                        new_pos = player.copy()
                        new_pos[1] += int(dc)
                        if self._inside(new_pos):
                            # Check collision with teammates
                            if not any(
                                    np.all(new_pos == teammate) for j, teammate in enumerate(self.players) if j != i):
                                self.players[i] = new_pos
                else:  # 40% chance for small random movement
                    random_move = random.choice(moves)
                    new_pos = player + random_move
                    if self._inside(new_pos):
                        if not any(np.all(new_pos == teammate) for j, teammate in enumerate(self.players) if j != i):
                            self.players[i] = new_pos
            # If close to ball, make small supporting movements
            else:
                if random.random() < 0.3:  # 30% chance to move
                    random_move = random.choice(moves)
                    new_pos = player + random_move
                    if self._inside(new_pos):
                        if not any(np.all(new_pos == teammate) for j, teammate in enumerate(self.players) if j != i):
                            # Don't get too close to ball if not the owner
                            ball_dist = abs(new_pos[0] - self.ball[0]) + abs(new_pos[1] - self.ball[1])
                            if ball_dist >= 1:  # Keep some distance from ball
                                self.players[i] = new_pos

    # ---------- удар ----------
    def _shoot(self, owner_idx, direction):
        self.ball = self.players[owner_idx].copy()
        reward, done = 0, False
        while True:
            self.ball[1] += direction
            if not self._inside(self.ball):
                break
            if self.ball[1] == (self.GRID_W - 1 if direction > 0 else 0):
                reward = 10 if direction > 0 else -10
                done = True
                self.goals += (1 if direction > 0 else 0)
                break
        self._resolve_ball_owner()
        return reward, done

    # ---------- пас ----------
    def _pass(self, owner_idx, accuracy):
        neighbors = []
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for dr, dc in moves:
            n = self.players[owner_idx] + [dr, dc]
            if self._inside(n):
                if (not any(np.all(n == p) for p in self.players)) and \
                        (not any(np.all(n == o) for o in self.opp)):
                    neighbors.append(n)
        if not neighbors:
            return 0, False
        if random.random() < accuracy:
            self.ball = random.choice(neighbors).copy()
        else:
            self.ball = random.choice(neighbors) + random.choice(moves)
            self.ball = np.clip(self.ball, 0,
                                [self.GRID_H - 1, self.GRID_W - 1])
        self._resolve_ball_owner()
        return 0, False

    # ---------- кому мяч ----------
    def _resolve_ball_owner(self):
        for i, p in enumerate(self.players):
            if np.all(p == self.ball):
                self.ball_id = i
                return
        for i, o in enumerate(self.opp):
            if np.all(o == self.ball):
                self.ball_id = random.randrange(self.PLAYERS)
                self.ball = self.players[self.ball_id].copy()
                return


    def _opp_policy(self):
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        for i, o in enumerate(self.opp):
            # -------- ВРАТАРЬ --------
            if i == self.OPP_GOALKEEPER_ID:
                # стоит на линии ворот (x=21) и в рамке 4-9
                if o[1] != 21:
                    self.opp[i][1] = 21
                if not (4 <= o[0] <= 9):
                    self.opp[i][0] = random.randint(4, 9)

                # отбиваем, если мяч рядом
                if abs(o[0] - self.ball[0]) + abs(o[1] - self.ball[1]) <= 1:
                    self.ball = np.array([7, 10])
                    self._resolve_ball_owner()
                continue

            # -------- ПОЛЕВЫЕ (без изменений) --------
            if np.all(o == self.ball):
                if random.random() < 0.7:
                    self._shoot_opp(i, -1)
                else:
                    self._pass_opp(i, 0.75)
                return 0, False

            dist = abs(o[0] - self.ball[0]) + abs(o[1] - self.ball[1])
            if dist > 1:
                dr = np.sign(self.ball[0] - o[0])
                dc = np.sign(self.ball[1] - o[1])
                if random.random() < 0.7:
                    if dr != 0 and abs(self.ball[0] - o[0]) > 1:
                        new = o.copy();
                        new[0] += int(dr)
                        if self._inside(new) and not any(
                                np.all(new == other) for j, other in enumerate(self.opp) if j != i):
                            self.opp[i] = new
                    elif dc != 0 and abs(self.ball[1] - o[1]) > 1:
                        new = o.copy();
                        new[1] += int(dc)
                        if self._inside(new) and not any(
                                np.all(new == other) for j, other in enumerate(self.opp) if j != i):
                            self.opp[i] = new
                else:
                    new = o + random.choice(moves)
                    if self._inside(new) and not any(
                            np.all(new == other) for j, other in enumerate(self.opp) if j != i):
                        self.opp[i] = new
        return 0, False
    # ---------- удар / пас СОПЕРНИКА ----------
    def _shoot_opp(self, owner_idx, direction):
        self.ball = self.opp[owner_idx].copy()
        reward, done = 0, False
        while True:
            self.ball[1] += direction
            if not self._inside(self.ball):
                break
            if self.ball[1] == (self.GRID_W - 1 if direction > 0 else 0):
                reward = 10 if direction > 0 else -10
                done = True
                self.goals += (1 if direction > 0 else 0)
                break
        self._resolve_ball_owner()
        return reward, done

    def _pass_opp(self, owner_idx, accuracy):
        neighbors = []
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for dr, dc in moves:
            n = self.opp[owner_idx] + [dr, dc]
            if self._inside(n):
                if (not any(np.all(n == o) for o in self.opp)) and \
                        (not any(np.all(n == p) for p in self.players)):
                    neighbors.append(n)
        if not neighbors:
            return 0, False
        if random.random() < accuracy:
            self.ball = random.choice(neighbors).copy()
        else:
            self.ball = random.choice(neighbors) + random.choice(moves)
            self.ball = np.clip(self.ball, 0,
                                [self.GRID_H - 1, self.GRID_W - 1])
        self._resolve_ball_owner()
        return 0, False

    # ---------- рендер ----------
    def render(self):
        if self.render_mode == "human":
            self._draw()
            pygame.display.flip()
            pygame.time.delay(120)
        else:
            print(f"Step {self.steps:3d}  ball{self.ball}")

    def _pygame_init(self):
        if self.screen is None:
            pygame.init()
            self.CELL = 30
            self.W = self.GRID_W * self.CELL
            self.H = self.GRID_H * self.CELL
            self.screen = pygame.display.set_mode((self.W, self.H))
            pygame.display.set_caption("22×14 6v6 DQN Football")

    def _draw(self):
        self._pygame_init()
        self.screen.fill(self.bg)
        CELL = self.CELL
        # сетка
        for r in range(self.GRID_H):
            for c in range(self.GRID_W):
                pygame.draw.rect(self.screen, self.line,
                                 (c * CELL, r * CELL, CELL, CELL), 1)
        # линия офсайда
        ox = int((self.OFFSIDE_LINE + 0.5) * CELL)
        pygame.draw.line(self.screen, self.offside_col,
                         (ox, 0), (ox, self.H), 2)
        # ворота
        pygame.draw.rect(self.screen, (0, 0, 255),
                         (0, 4 * CELL, 10, 6 * CELL))
        pygame.draw.rect(self.screen, (255, 0, 0),
                         (self.W - 10, 4 * CELL, 10, 6 * CELL))
        # игроки
        for i, p in enumerate(self.players):
            pygame.draw.circle(self.screen, self.colors_own[i],
                               (p[1] * CELL + CELL // 2, p[0] * CELL + CELL // 2), 10)
        for o in self.opp:
            pygame.draw.circle(self.screen, self.colors_opp,
                               (o[1] * CELL + CELL // 2, o[0] * CELL + CELL // 2), 10)
        # мяч
        br, bc = self.ball
        pygame.draw.circle(self.screen, self.ball_col,
                           (bc * CELL + CELL // 2, br * CELL + CELL // 2), 7)


# ------------------------ проверяем среду --------------------------
if __name__ == "__main__":
    env = MiniFootballEnv(render_mode=None)
    check_env(env)
    print("Environment check passed")

    # --------------------- обучение DQN ------------------------------
    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=1e-3,
        buffer_size=300_000,
        learning_starts=10_000,
        batch_size=256,
        gamma=0.95,
        exploration_fraction=0.4,
        exploration_final_eps=0.05,
        train_freq=4,
        target_update_interval=1_000,
        max_grad_norm=10,
        verbose=1,
        tensorboard_log="./tensorboard/football_dqn/"
    )

    model.learn(total_timesteps=1_000)
    model.save("football_dqn")

    # --------------------- демо --------------------------------------
    env = MiniFootballEnv(render_mode="human")
    obs, _ = env.reset()
    clock = pygame.time.Clock()

    while True:
        clock.tick(8)  # 8 FPS – медленно и наглядно
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit();
                sys.exit()

        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(action)
        env.render()


        if done:
            obs, _ = env.reset()
            pygame.time.delay(1000)