import torch
import torch.nn as nn
import torch.optim as optim
from algorithms.ppo.ICM import ICM
from algorithms.ppo.networkforppo import Network
from utilities.OUNoise import OUNoise
from utilities.utilities import hard_update, gumbel_softmax, onehot_from_logits
class PPOAgent:
    def __init__(self, in_actor, hidden_in_actor, hidden_out_actor, out_actor, in_critic, hidden_in_critic, hidden_out_critic,
                 rnn_num_layers, rnn_hidden_size_actor, rnn_hidden_size_critic, lr_actor=1.0e-3, lr_critic=1.0e-3,icm_active= False ,icm_gamma = 1. ,
                 gamma=0.99, clip_epsilon=0.2, device='cpu', rnn=True, tau=0.02):
        # 初始化 actor 网络
        self.actor = Network(in_actor, hidden_in_actor, hidden_out_actor, out_actor, rnn_num_layers, rnn_hidden_size_actor, device, actor=True, rnn=rnn)
        self.target_actor = Network(in_actor, hidden_in_actor, hidden_out_actor, out_actor, rnn_num_layers, rnn_hidden_size_actor, device, actor=True, rnn=rnn)
        # 初始化 critic 网络
        self.critic = Network(in_critic, hidden_in_critic, hidden_out_critic, 1, rnn_num_layers, rnn_hidden_size_critic, device, actor=False, rnn=rnn)
        self.target_critic = Network(in_critic, hidden_in_critic, hidden_out_critic, 1, rnn_num_layers, rnn_hidden_size_critic, device, actor=False, rnn=rnn)
        self.noise = OUNoise(out_actor, scale=1.0)
        # 复制初始参数到目标网络
        hard_update(self.target_actor, self.actor)
        hard_update(self.target_critic, self.critic)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.device = device
        self.tau = tau
        self.lr_actor = lr_actor

        self.icm_active = icm_active
        self.icm_gamma = icm_gamma
        if self.icm_active:
            # 初始化 ICM 模块
            state_dim = in_actor -1  # 状态维度30, actor 输入31
            action_dim = out_actor
            hidden_dim = hidden_in_actor
            self.icm = ICM(state_dim, action_dim, hidden_dim)
            self.icm_optimizer = torch.optim.Adam(self.icm.parameters(), lr=lr_actor)
    # def _hard_update(self, target, source):
    #     for target_param, param in zip(target.parameters(), source.parameters()):
    #         target_param.data.copy_(param.data)

    # def soft_update(self, target, source, tau):
    #     for target_param, param in zip(target.parameters(), source.parameters()):
    #         target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)

    def act(self, his, obs, noise=0.0):
        his = his.to(self.device)
        obs = obs.to(self.device)
        action = self.actor(his,obs).cpu() + noise*self.noise.noise()
        action = action.clamp(-1, 1)
        return action

    def target_act(self, his, obs, noise=0.0):
        his = his.to(self.device)
        obs = obs.to(self.device)
        action = self.target_actor(his, obs).cpu() + noise * self.noise.noise()
        action = action.clamp(-1, 1)
        return action