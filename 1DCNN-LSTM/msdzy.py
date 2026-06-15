

import numpy as np

def _compute_reward(self):
# 目标队形的距离
    target_distance = 5.0
# 假设目标队形中无人机间距为5
    formation_reward = -np.mean([
        abs(np.linalg.norm(self.uav_states[i, :2] - self.uav_states[j, :2]) - target_distance)
        for i in range(self.num_uavs) for j in range(i + 1, self.num_uavs)
    ])

    # 碰撞惩罚
    collision_penalty = -10.0 * np.sum([
        1 for i in range(self.num_uavs) for j in range(i + 1, self.num_uavs)
        if np.linalg.norm(self.uav_states[i, :2] - self.uav_states[j, :2]) < 0.5
    ])

    # 速度一致性奖励
    velocity_variance = -np.var(self.uav_states[:, 2:])

    # 综合奖励
    reward = 1.0 * formation_reward + 10.0 * collision_penalty + 0.5 * velocity_variance
    return reward


from stable_baselines3 import PPO

# 自定义策略网络
policy_kwargs = dict(
    net_arch=[dict(pi=[256, 256], vf=[256, 256])]  # 策略和价值网络分别为两层，每层256神经元
)

# 创建PPO模型
model = PPO(
    "MlpPolicy",  # 使用多层感知机策略
    env,          # 训练环境
    learning_rate=3e-4,
    n_steps=256,
    batch_size=64,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    policy_kwargs=policy_kwargs,  # 自定义策略网络
    verbose=1
)


from stable_baselines3.common.env_util import make_vec_env

# 创建并行训练环境
num_envs = 4  # 并行环境数量
env = make_vec_env(lambda: UAVFormationEnv(num_uavs=5), n_envs=num_envs)

