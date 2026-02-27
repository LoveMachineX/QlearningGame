import numpy as np
import matplotlib.pyplot as plt


class MiniMotaEnv:
    """自定义游戏环境"""

    def __init__(self):
        # Custom grid, using different numbers to represent different objects.
        # 0: empty space, 1: wall, 2: key, 3: door, 4: monster, 5: stairs, 6: health potion, 7: sword
        self.initial_grid = np.array([
            [1, 1, 1, 1, 1, 1, 1],
            [1, 0, 7, 0, 6, 0, 1],
            [1, 0, 2, 4, 0, 0, 1],
            [1, 1, 3, 1, 3, 1, 1],
            [1, 4, 0, 1, 6, 0, 1],
            [1, 6, 4, 6, 4, 5, 1],
            [1, 1, 1, 1, 1, 1, 1]
        ])
        self.grid = np.copy(self.initial_grid)

        # Origin position (Player)
        self.player_pos = [1, 1]

        # Player Attributes
        self.hp = 100          # health point
        self.attack = 10       # attack point
        self.has_key = False   # has key or not
        self.game_over = False
        self.reach_exit = False
        self.get_sword = False

        # Monster property
        self.monster_hp = 30   # monster's health point
        self.monster_attack = 5  # monster's attack point

    def reset(self):
        """Reset environment"""
        self.grid = np.copy(self.initial_grid)
        self.player_pos = [1, 1]
        self.hp = 100
        self.has_key = False
        self.game_over = False
        self.reach_exit = False
        self.get_sword = False
        return self._get_state()

    def _get_state(self):
        """Get current state"""
        row, col = self.player_pos
        cell_type = self.grid[row, col]
        # state = (PositionX, PositionY, has key or not, current cell type, remaining health level)
        # Discretize the health points to prevent state explosion.
        hp_level = min(self.hp // 10, 10)  # divide 100 into 11 levels
        return (row, col, int(self.has_key), cell_type, hp_level)

    def step(self, action):
        """
        Take a step in the environment
        action: 0:up, 1:down, 2:left, 3:right
        """
        if self.game_over or self.reach_exit:
            return self._get_state(), 0, True, {}

        # Take step
        row, col = self.player_pos
        new_row, new_col = row, col

        if action == 0:    # Up
            new_row -= 1
        elif action == 1:  # Down
            new_row += 1
        elif action == 2:  # Left
            new_col -= 1
        elif action == 3:  # Right
            new_col += 1

        # Hitting wall detection
        if self.grid[new_row, new_col] == 1:
            return self._get_state(), -1, False, {}  # punishment: -1 point for hitting wall

        # Update position
        self.player_pos = [new_row, new_col]
        cell_type = self.grid[new_row, new_col]
        reward = -0.1  # Given tiny punishment for moving, it will encourage agent to find the cloest path

        # Handle different cell types
        if cell_type == 2:  # key
            self.has_key = True
            self.grid[new_row, new_col] = 0  # pick key
            reward += 20
            print("Get key！")

        elif cell_type == 3:  # door
            if self.has_key:
                self.grid[new_row, new_col] = 0  # open the door
                reward += 30
                print("Open the door！")
            else:
                # No key, can not pass the door
                self.player_pos = [row, col]
                reward = -30
                print("Need key！")

        elif cell_type == 4:  # monster
            # Combat Settlement
            damage_to_monster = self.attack
            damage_to_player = max(0, self.monster_attack)

            if damage_to_monster >= self.monster_hp:
                # victory
                self.grid[new_row, new_col] = 0
                self.hp -= damage_to_player
                reward += 60
                print(f"Victory！Loss {damage_to_player} health points")
            else:
                # lose
                self.player_pos = [row, col]
                reward = -10
                print("Lose！")

            # Death
            if self.hp <= 0:
                self.game_over = True
                reward = -100
                print("Game Over！")

        elif cell_type == 5:  # Stair（Final point）
            self.reach_exit = True
            reward = 100
            print("Congratulations！")

        elif cell_type == 6:  # Health potion
            self.hp = min(100, self.hp + 20)
            self.grid[new_row, new_col] = 0
            reward += 15
            print(f"Get health potion！Current health points:{self.hp}")

        elif cell_type == 7: # Sword
            self.get_sword = True
            self.grid[new_row, new_col] = 0
            self.attack += 30
            reward += 15
            print("Get sword！Attack up!")

        return self._get_state(), reward, self.game_over or self.reach_exit, {}

