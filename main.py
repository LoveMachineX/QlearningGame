"""
强化学习游戏环境 - 简易迷宫游戏
使用Q-learning算法训练智能体
"""

import matplotlib.pyplot as plt
from IPython import display
import pygame
import numpy as np
import sys
import time
from render import PygameRenderer
from Qlearning import QLearningAgent
from game import MiniMotaEnv


def test_agent_pygame(agent, max_steps=30, delay=0.5):
    """使用Pygame测试训练好的智能体（连续动画）"""

    env = MiniMotaEnv()
    state = env.reset()

    # 创建渲染器
    renderer = PygameRenderer(cell_size=80)

    total_reward = 0
    step_count = 0

    # 动作名称
    action_names = ['↑ 上', '↓ 下', '← 左', '→ 右']

    running = True
    clock = pygame.time.Clock()

    # 初始化显示
    running = renderer.render(env.grid, env.player_pos, env.hp, env.has_key,
                              step_count, total_reward)
    pygame.time.wait(int(delay * 1000))

    while running and not env.game_over and not env.reach_exit and step_count < max_steps:
        # 处理事件
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    pygame.time.wait(500)

        # Agent选择动作
        action = agent.choose_action(state)

        # 执行动作
        next_state, reward, done, _ = env.step(action)

        # 更新总奖励
        total_reward += reward
        step_count += 1

        # 渲染当前状态
        running = renderer.render(env.grid, env.player_pos, env.hp, env.has_key,
                                  step_count, total_reward)

        # 显示动作信息在控制台
        action_msg = f"步骤 {step_count}: {action_names[action]}, 奖励: {reward:.1f}"
        print(action_msg)

        # 等待一段时间，以便观察
        pygame.time.wait(int(delay * 1000))

        state = next_state

    # 显示最终结果
    result_color = (0, 255, 0) if env.reach_exit else (255, 0, 0)
    result_text = "🎉 成功到达出口！" if env.reach_exit else "❌ 测试失败"

    # 在游戏窗口上方显示结果
    screen = renderer.screen
    overlay = pygame.Surface((renderer.width, 50))
    overlay.set_alpha(200)
    overlay.fill((200, 200, 200))
    screen.blit(overlay, (0, 0))

    text = renderer.font.render(result_text, True, result_color)
    text_rect = text.get_rect(center=(renderer.width // 2, 25))
    screen.blit(text, text_rect)
    pygame.display.flip()

    print(f"\n{result_text}")
    print(f"总步数: {step_count}, 总奖励: {total_reward:.1f}")

    # 等待用户关闭窗口
    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                waiting = False
            elif event.type == pygame.KEYDOWN:
                waiting = False
        clock.tick(30)

    pygame.quit()



def train_agent(episodes, max_steps):
    """训练智能体"""
    # Qlearning parameter
    learning_rate = 0.1
    discount = 0.95
    epsilon = 0.3

    env = MiniMotaEnv()
    agent = QLearningAgent(state_size=None, action_size=4, learning_rate=learning_rate, discount=discount,epsilon=epsilon)

    # Recording the training process
    rewards_history = []
    success_history = []

    # Training
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0

        # Decay the exploration rate
        agent.epsilon = max(0.01, 0.3 * (1 - episode / episodes))

        for step in range(max_steps):
            # Choose action
            action = agent.choose_action(state)

            # Acting
            next_state, reward, done, _ = env.step(action)

            # Learning
            agent.learn(state, action, reward, next_state, done)

            total_reward += reward
            state = next_state

            if done:
                break

        # Recording result
        rewards_history.append(total_reward)
        success_history.append(1 if env.reach_exit else 0)

        # Log progress every 50 episodes.
        if (episode + 1) % 50 == 0:
            success_rate = np.mean(success_history[-50:])
            print(f"Episode {episode + 1}/{episodes}, Average Reward: {np.mean(rewards_history[-50:]):.1f}, Success Rate: {success_rate:.2%}")

    return agent, rewards_history, success_history


def plot_results(rewards_history, success_history):
    """绘制训练结果"""

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(rewards_history)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Training Reward Curve')

    plt.subplot(1, 2, 2)
    # Compute the 50-episode moving average of the success rate.
    success_rate = [np.mean(success_history[max(0, i-50):i+1]) for i in range(len(success_history))]
    plt.plot(success_rate)
    plt.xlabel('Episode')
    plt.ylabel('Success Rate')
    plt.title('Completion Rate')
    plt.ylim(0, 1)

    plt.tight_layout()
    plt.show()


def test_agent(agent, max_steps=30):
    """测试训练好的智能体"""

    env = MiniMotaEnv()
    state = env.reset()
    time.sleep(1)

    total_reward = 0
    step_count = 0

    while not env.game_over and not env.reach_exit and step_count < max_steps:
        # Agent choose action
        action = agent.choose_action(state)

        # Acting
        next_state, reward, done, _ = env.step(action)

        # Displayment
        display.clear_output(wait=True)
        print(f"Step {step_count+1}, Action: {['Up','Down','Left','Right'][action]}, Reward: {reward}")
        time.sleep(1)

        state = next_state
        total_reward += reward
        step_count += 1

    if env.reach_exit:
        print(f"Congratulations！ Total Step: {step_count}, Total Reward: {total_reward}")
    else:
        print(f"Test failed. You are lost.")


def check_key_state(agent, state=(1, 1, 0, 0, 10)):
    """查看某个关键状态的学习结果"""
    if state in agent.q_table:
        print(f"起点状态的Q值: {agent.q_table[state]}")
    else:
        print("该状态不在Q表中")


def main_with_pygame():
    """使用Pygame的主函数"""

    print("=" * 50)
    print("开始训练Q-learning智能体...")
    print("=" * 50)

    # 训练参数
    episodes = 1000
    max_steps_per_episode = 100

    # 训练
    agent, rewards_history, success_history = train_agent(episodes, max_steps_per_episode)

    print("\n训练完成！")
    print("=" * 50)

    # 绘制学习曲线
    print("\n绘制训练结果...")
    plot_results(rewards_history, success_history)

    # 使用Pygame测试
    print("\n开始Pygame动画测试（按ESC退出）...")
    agent.epsilon = 0  # 测试模式（不探索）
    test_agent_pygame(agent, max_steps=30, delay=0.5)


if __name__ == "__main__":
    main_with_pygame()