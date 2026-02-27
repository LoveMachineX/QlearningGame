import pygame

class PygameRenderer:
    """使用Pygame渲染游戏界面"""

    def __init__(self, cell_size=80):
        pygame.init()
        self.cell_size = cell_size
        self.grid_size = 7
        self.width = self.grid_size * cell_size
        self.height = self.grid_size * cell_size + 50  # 额外空间显示状态

        # 设置颜色
        self.colors = {
            0: (255, 255, 255),  # 空格 - 白色
            1: (100, 100, 100),  # 墙 - 灰色
            2: (255, 255, 0),  # 钥匙 - 黄色
            3: (150, 75, 0),  # 门 - 棕色
            4: (255, 0, 0),  # 怪物 - 红色
            5: (0, 255, 0),  # 楼梯 - 绿色
            6: (255, 192, 203),  # 血瓶 - 粉色
            7: (192, 192, 192),  # 剑 - 银色
            8: (0, 0, 255)  # 玩家 - 蓝色
        }

        # 设置字体
        self.font = pygame.font.Font(None, 36)
        self.small_font = pygame.font.Font(None, 24)

        # 创建窗口
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("MiniMota 游戏测试")

        # 符号映射
        self.symbols = {
            0: "·", 1: "W", 2: "K", 3: "D",
            4: "M", 5: "G", 6: "P", 7: "S", 8: "A"
        }

    def render(self, grid, player_pos, hp, has_key, step_info=None, total_reward=None):
        """渲染游戏界面"""
        # 处理Pygame事件
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False

        # 清空屏幕
        self.screen.fill((255, 255, 255))

        # 创建网格显示
        grid_display = grid.copy()
        r, c = player_pos
        grid_display[r, c] = 8

        # 绘制网格和元素
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                x = j * self.cell_size
                y = i * self.cell_size

                # 绘制单元格背景
                cell_value = grid_display[i, j]
                color = self.colors[cell_value]
                pygame.draw.rect(self.screen, color, (x, y, self.cell_size, self.cell_size))
                pygame.draw.rect(self.screen, (0, 0, 0), (x, y, self.cell_size, self.cell_size), 2)

                # 绘制符号
                symbol = self.symbols[cell_value]
                text = self.font.render(symbol, True, (0, 0, 0))
                text_rect = text.get_rect(center=(x + self.cell_size // 2, y + self.cell_size // 2))
                self.screen.blit(text, text_rect)

        # 绘制状态信息
        status_y = self.height - 40
        status_text = f"HP: {hp}  |  Key: {has_key}  |  Step: {step_info if step_info else 0}  |  Total Reward: {total_reward if total_reward else 0:.1f}"
        text = self.small_font.render(status_text, True, (0, 0, 0))
        text_rect = text.get_rect(center=(self.width // 2, status_y))
        self.screen.blit(text, text_rect)

        # 更新显示
        pygame.display.flip()

        return True

