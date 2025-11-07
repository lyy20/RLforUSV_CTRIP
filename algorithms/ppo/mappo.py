import torch
import torch.nn as nn
import numpy as np
from torch import optim
torch.autograd.set_detect_anomaly(False)

from algorithms.ppo.ppo import PPOAgent
import torch.nn.functional as f
from utilities.utilities import soft_update, transpose_to_tensor, transpose_list, gumbel_softmax
from torch.distributions import kl_divergence  # 引入KL散度计算

LOG_SIG_MAX = 2
LOG_SIG_MIN = -20

# 定义GAE计算函数
def calculate_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """
    计算广义优势估计（GAE）
    :param rewards: 奖励列表
    :param values: 值函数估计列表
    :param dones: 结束标志列表
    :param gamma: 折扣因子
    :param lam: GAE参数
    :return: 优势估计列表
    """
    advantages = []
    advantage = 0
    next_value = 0
    for r, v, d in zip(reversed(rewards), reversed(values), reversed(dones)):
        td_error = r + gamma * next_value * (1 - d) - v
        advantage = td_error + gamma * lam * advantage * (1 - d)
        advantages.insert(0, advantage)
        next_value = v
    advantages = torch.tensor(advantages, dtype=torch.float32)
    return advantages

class MAPPO:
    def __init__(self, num_agents=3, num_landmarks=1, num_obstacles=5, landmark_depth=15., discount_factor=0.99, tau=0.02,
                 lr_actor=1.0e-3, lr_critic=1.0e-3, gamma=0.99, clip_epsilon=0.2, device='cpu', rnn=True, icm_active = True,icm_gamma = 1.,PPO_method= 'Clip', dim_1=64, dim_2=32):
        super(MAPPO, self).__init__()

        # 计算actor网络的输入维度
        in_actor = 1 * 2 * 2 + num_landmarks * 2 + (num_agents - 1) * 2 + num_landmarks + num_landmarks  +4 * num_obstacles + 1
        hidden_in_actor = dim_2
        hidden_out_actor = int(hidden_in_actor / 2)
        out_actor = 1

        # 计算critic网络的输入维度
        in_critic = in_actor * num_agents
        hidden_in_critic = dim_2
        hidden_out_critic = int(hidden_in_critic / 2)

        # RNN相关参数
        rnn_num_layers = 2
        rnn_hidden_size_actor = dim_1
        rnn_hidden_size_critic = dim_1

        # 创建多个相同配置的PPOAgent实例
        self.mappo_agents = [PPOAgent(in_actor, hidden_in_actor, hidden_out_actor, out_actor, in_critic, hidden_in_critic,
                                      hidden_out_critic, rnn_num_layers, rnn_hidden_size_actor, rnn_hidden_size_critic,
                                      lr_actor=lr_actor, lr_critic=lr_critic, gamma=gamma, clip_epsilon=clip_epsilon,icm_active = icm_active,icm_gamma = icm_gamma,
                                      device=device, rnn=rnn, tau=tau) for _ in range(num_agents)]

        self.discount_factor = discount_factor
        self.tau = tau
        self.iter = 0
        self.iter_delay = 0 # 新增：策略网络更新计数器


        self.rnn = rnn
        self.PPO_method = PPO_method
        # initial priority for the experienced replay buffer
        self.priority = 1.
        self.policy_freq = 2 # 新增：策略网络更新频率
        self.device = device
        
    def get_actors(self):
        """get actors of all the agents in the MAPPO object"""
        actors = [ppo_agent.actor for ppo_agent in self.mappo_agents]
        return actors

    def get_target_actors(self):
        """get target_actors of all the agents in the MAPPO object"""
        target_actors = [ppo_agent.target_actor for ppo_agent in self.mappo_agents]
        return target_actors

    def act(self, his_all_agents, obs_all_agents, noise=0.0):
        """get actions from all agents in the MAPPO object"""
        actions_next = [agent.act(his, obs, noise) for agent, his, obs in zip(self.mappo_agents, his_all_agents, obs_all_agents)]
        return actions_next

    def target_act(self, his_all_agents, obs_all_agents):
        """get target network actions from all the agents in the MAPPO object """
        target_actions_next = [ppo_agent.target_act(his, obs) for ppo_agent, his, obs in zip(self.mappo_agents, his_all_agents, obs_all_agents)]
        return target_actions_next

    def update(self, samples, agent_number, logger):
        """
        更新所有智能体的actor和critic网络。

        参数:
        samples (tuple): 从回放缓冲区中随机采样的样本元组，包含(observations, full observations, actions, rewards, next observations, full next observations, and episode end masks)。
        """

        #update 函数的网络更新过程基本符合 PPO 算法的步骤，但在计算优势函数和策略比率时存在一些问题，需要进行改进。建议使用 GAE 来计算优势函数，并正确计算策略比率，以提高训练的稳定性和性能。
        his_obs, his_act, obs, action, reward, next_obs, done = map(transpose_to_tensor, samples)
        obs_full = torch.cat(obs, dim=1)
        next_obs_full = torch.cat(next_obs, dim=1)
        action = torch.cat(action, dim=1)
        obs_act_full = torch.cat((obs_full, action), dim=1)

        his = []
        for i in range(len(his_obs)):
            his.append(torch.cat((his_obs[i], his_act[i]), dim=2))
        his_full = torch.cat(his, dim=2)

        agent = self.mappo_agents[agent_number]
        # agent.critic_optimizer.zero_grad()
        # agent.actor_optimizer.zero_grad()
        if agent.icm_active:
            # 计算 ICM 内在奖励
            state = obs_full
            next_state = next_obs_full
            predicted_next_state_encoded, predicted_action = agent.icm(state, next_state, action)
            next_state_encoded = agent.icm.encoder(next_state)
            
            # 前向模型损失
            forward_loss = f.mse_loss(predicted_next_state_encoded, next_state_encoded)
            # 反向模型损失
            inverse_loss = f.mse_loss(predicted_action, action)
            icm_loss = forward_loss + inverse_loss
            
            agent.icm_optimizer.zero_grad()
            icm_loss.backward()
            agent.icm_optimizer.step()
            # 计算内在奖励
            intrinsic_reward = forward_loss.detach()
            # 结合内在奖励和外在奖励
            combined_reward = reward[agent_number] + intrinsic_reward * agent.icm_gamma
        # 更新 critic
        agent.critic_optimizer.zero_grad()
        # if self.rnn:
        #     target_actions_next = agent.target_act(his_full, next_obs_full)
        # else:
        #     target_actions_next = agent.target_act(his_full, obs_act_full)
        target_actions_next = agent.target_act(his_full, next_obs_full)
        target_q1_next,target_q2_next = agent.target_critic(his_full.to(self.device), torch.cat([next_obs_full, target_actions_next], dim=-1).to(self.device))
        target_q_next = torch.min(target_q1_next,target_q2_next)
        if agent.icm_active:
            y = combined_reward[agent_number].view(-1, 1).to(self.device) + agent.gamma * target_q_next * (1 - done[agent_number].view(-1, 1)).to(self.device)
        else:
            y = reward[agent_number].view(-1, 1).to(self.device) + agent.gamma * target_q_next * (1 - done[agent_number].view(-1, 1)).to(self.device)
        critic_input = his_full.clone()
        action_input = torch.cat([obs_full, action], dim=-1).clone()

        q1,q2 = agent.critic(critic_input, action_input)
        critic_loss = nn.MSELoss()(q1, y.detach()) + nn.MSELoss()(q2, y.detach())
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), max_norm=0.5)
        agent.critic_optimizer.step()



        # Delayed policy updates
        if self.iter_delay % self.policy_freq == 0:
            # 计算值函数估计列表
            q = torch.min(q1,q2)
            values = q.detach().squeeze().tolist()
            rewards = reward[agent_number].tolist()
            dones = done[agent_number].tolist()
            # 计算GAE
            advantages = calculate_gae(rewards, values, dones, gamma=agent.gamma)
            advantages = advantages.to(self.device)
            # 更新 actor
            agent.actor_optimizer.zero_grad()
            # curr_action = agent.actor(his_full, obs_full)
            # if self.rnn :
            #     log_prob = agent.actor.get_log_prob(his_full, obs_full, action)
            #     old_log_prob = agent.target_actor.get_log_prob(his_full, obs_full, action).detach()
            #     ratio = torch.exp(log_prob- old_log_prob)
            # else:
            #     log_prob = agent.actor.get_log_prob(his_full, obs_act_full, action)
            #     old_log_prob = agent.target_actor.get_log_prob(his_full, obs_act_full, action).detach()
            #     ratio = torch.exp(log_prob- old_log_prob)
            log_prob = agent.actor.get_log_prob(his_full, obs_full, action)
            old_log_prob = agent.target_actor.get_log_prob(his_full, obs_full, action).detach()
            log_ratio = log_prob - old_log_prob
            ratio = torch.exp(torch.clamp(log_ratio, min=LOG_SIG_MIN, max=LOG_SIG_MAX))  # 限制对数比率的范围
            if self.PPO_method == 'Clip' :
                actor_loss = -torch.min(ratio * advantages, torch.clamp(ratio, 1 - agent.clip_epsilon, 1 + agent.clip_epsilon) *advantages).mean()
            elif self.PPO_method == 'Penalty':
                # 计算KL散度惩罚项
                # new_dist = agent.actor.get_distribution(his_full, obs_full if self.rnn else obs_act_full)  # 假设 Network 类有 get_distribution 方法
                # old_dist = agent.target_actor.get_distribution(his_full, obs_full if self.rnn else obs_act_full)
                new_dist = agent.actor.get_distribution(his_full, obs_full )  # 假设 Network 类有 get_distribution 方法
                old_dist = agent.target_actor.get_distribution(his_full, obs_full )
                kl_div = kl_divergence(new_dist, old_dist).mean()
                # 惩罚系数，可以根据实际情况调整
                kl_coeff = 0.1
                # 基于惩罚项的actor损失
                actor_loss = -(ratio * advantages).mean() + kl_coeff * kl_div
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), max_norm=0.5)
            agent.actor_optimizer.step()
            al = actor_loss.cpu().detach().item()
            cl = critic_loss.cpu().detach().item()
            if logger is not None:
                logger.add_scalars('agent%i/losses' % agent_number,
                                {'critic loss': cl,
                                 'actor_loss': al},
                                self.iter)
        # 计算TD误差作为新的优先级(PER)
        loss_mse = torch.nn.MSELoss(reduction='none')
        td_error_1 = loss_mse(q1, y.detach())
        td_error_2 = loss_mse(q2, y.detach())
        td_error = torch.max(td_error_1, td_error_2).squeeze()
        
        new_priorities = td_error.cpu().detach().numpy()
        return new_priorities
    def update_targets(self):
        """soft update targets"""
        # ----------------------- update target networks ----------------------- #
        self.iter += 1
        self.iter_delay += 1
        for ppo_agent in self.mappo_agents:
            soft_update(ppo_agent.target_actor, ppo_agent.actor, self.tau)
            soft_update(ppo_agent.target_critic, ppo_agent.critic, self.tau)