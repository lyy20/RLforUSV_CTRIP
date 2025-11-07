import torch
import torch.nn as nn
import torch.nn.functional as f
from torch.distributions.normal import Normal
from torch.nn import MultiheadAttention
import numpy as np
LOG_SIG_MAX = 2
LOG_SIG_MIN = -20

def hidden_init(layer):
    fan_in = layer.weight.data.size()[0]
    lim = 1. / torch.sqrt(torch.tensor(fan_in, dtype=torch.float))
    return (-lim, lim)

class ACLNetwork(nn.Module):
    def __init__(self, input_size,input_rnn_size, hidden_in_dim, hidden_out_dim, output_dim, rnn_num_layers, rnn_hidden_size, device, actor=False, rnn=True):
        super(ACLNetwork, self).__init__()
        self.device = device
        self.rnn_num_layers = rnn_num_layers
        self.rnn_hidden_size = rnn_hidden_size
        self.rnn_active = rnn
        self.aux_mul = 1
        self.reparam_noise = 1e-6
        self.actor = actor

        self.rnn_clip = input_size - input_rnn_size
        # 简化 CNN 层
        # 两层 CNN 层
        self.conv1 = nn.Conv1d(in_channels=input_rnn_size, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.relu_conv = f.relu

        # 简化 LSTM 层
        if self.rnn_active:
            self.lstm = nn.LSTM(input_size=32, hidden_size=rnn_hidden_size, num_layers=rnn_num_layers, batch_first=True)
            self.aux_mul = 2

        # 简化多头注意力机制层
        # self.mha = MultiheadAttention(embed_dim=rnn_hidden_size if self.rnn_active else 16, num_heads=2)
        # 简单注意力机制
        self.query = nn.Linear(rnn_hidden_size, rnn_hidden_size)
        self.key = nn.Linear(rnn_hidden_size, rnn_hidden_size)
        self.value = nn.Linear(rnn_hidden_size, rnn_hidden_size)

        if actor:
            self.fc0 = nn.Linear(input_size - 1, rnn_hidden_size)
            self.fc1 = nn.Linear(rnn_hidden_size * self.aux_mul, hidden_in_dim)
            self.fc_mu = nn.Linear(hidden_in_dim, output_dim)
            self.fc_sigma = nn.Linear(hidden_in_dim, output_dim)
        else:
            self.fc0_q1 = nn.Linear(input_size, rnn_hidden_size)
            self.fc1_q1 = nn.Linear(rnn_hidden_size * self.aux_mul, hidden_in_dim)
            self.fc2_q1 = nn.Linear(hidden_in_dim, output_dim)
            self.fc0_q2 = nn.Linear(input_size, rnn_hidden_size)
            self.fc1_q2 = nn.Linear(rnn_hidden_size * self.aux_mul, hidden_in_dim)
            self.fc2_q2 = nn.Linear(hidden_in_dim, output_dim)

        self.nonlin = f.relu
        self.nonlin_tanh = torch.tanh
        self.reset_parameters()

    def reset_parameters(self):
        if self.actor:
            self.fc0.weight.data.uniform_(*hidden_init(self.fc0))
            self.fc1.weight.data.uniform_(*hidden_init(self.fc1))
            self.fc_mu.weight.data.uniform_(*hidden_init(self.fc_mu))
            self.fc_sigma.weight.data.uniform_(*hidden_init(self.fc_sigma))
        else:
            self.fc0_q1.weight.data.uniform_(*hidden_init(self.fc0_q1))
            self.fc1_q1.weight.data.uniform_(*hidden_init(self.fc1_q1))
            self.fc2_q1.weight.data.uniform_(*hidden_init(self.fc2_q1))
            self.fc0_q2.weight.data.uniform_(*hidden_init(self.fc0_q2))
            self.fc1_q2.weight.data.uniform_(*hidden_init(self.fc1_q2))
            self.fc2_q2.weight.data.uniform_(*hidden_init(self.fc2_q2))
    # 简单注意力机制
    def simple_attention(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.rnn_hidden_size)
        attn_probs = f.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, v)
        return output.squeeze(0)

    def forward(self, x1, x2):
        x1 = x1[:, :, :-self.rnn_clip]
        if self.actor:
            # CNN 处理
            x1 = x1.permute(0, 2, 1)  # 调整维度以适应 Conv1d
            x1 = self.relu_conv(self.conv1(x1))
            x1 = self.relu_conv(self.conv2(x1))
            x1 = x1.permute(0, 2, 1)  # 调整维度以适应后续处理


            if self.rnn_active:
                # LSTM 处理
                h0 = torch.zeros(self.rnn_num_layers, x1.size(0), self.rnn_hidden_size).to(self.device)
                c0 = torch.zeros(self.rnn_num_layers, x1.size(0), self.rnn_hidden_size).to(self.device)
                out, _ = self.lstm(x1, (h0, c0))
                out = out[:, -1, :]

            # 多头注意力机制处理
            # out = out.unsqueeze(0)
            # out, _ = self.mha(out, out, out)
            # out = out.squeeze(0)
            # 简单注意力机制处理
            out = out.unsqueeze(0)
            out = self.simple_attention(out)

            h00 = self.nonlin(self.fc0(x2))
            prob = torch.cat((out, h00), dim=1)
            prob = self.nonlin(self.fc1(prob))
            mean = self.fc_mu(prob)
            log_std = self.fc_sigma(prob)
            log_std = torch.clamp(log_std, min=LOG_SIG_MIN, max=LOG_SIG_MAX)
            return mean, log_std
        else:
            # Q1
            x1_q1 = x1.permute(0, 2, 1)
            x1_q1 = self.relu_conv(self.conv1(x1_q1))
            x1_q1 = self.relu_conv(self.conv2(x1_q1))
            x1_q1 = x1_q1.permute(0, 2, 1)
            if self.rnn_active:
                h0_q1 = torch.zeros(self.rnn_num_layers, x1_q1.size(0), self.rnn_hidden_size).to(self.device)
                c0_q1 = torch.zeros(self.rnn_num_layers, x1_q1.size(0), self.rnn_hidden_size).to(self.device)
                out_q1, _ = self.lstm(x1_q1, (h0_q1, c0_q1))
                out_q1 = out_q1[:, -1, :]
            out_q1 = out_q1.unsqueeze(0)
            # out_q1, _ = self.mha(out_q1, out_q1, out_q1)
            # out_q1 = out_q1.squeeze(0)
            out_q1 = self.simple_attention(out_q1)
            h00_q1 = self.nonlin(self.fc0_q1(x2))
            x_q1 = torch.cat((out_q1, h00_q1), dim=1)
            h1_q1 = self.nonlin(self.fc1_q1(x_q1))
            h2_q1 = self.fc2_q1(h1_q1)

            # Q2
            x1_q2 = x1.permute(0, 2, 1)
            x1_q2 = self.relu_conv(self.conv1(x1_q2))
            x1_q2 = self.relu_conv(self.conv2(x1_q2))
            x1_q2 = x1_q2.permute(0, 2, 1)
            if self.rnn_active:
                h0_q2 = torch.zeros(self.rnn_num_layers, x1_q2.size(0), self.rnn_hidden_size).to(self.device)
                c0_q2 = torch.zeros(self.rnn_num_layers, x1_q2.size(0), self.rnn_hidden_size).to(self.device)
                out_q2, _ = self.lstm(x1_q2, (h0_q2, c0_q2))
                out_q2 = out_q2[:, -1, :]
            out_q2 = out_q2.unsqueeze(0)
            # out_q2, _ = self.mha(out_q2, out_q2, out_q2)
            # out_q2 = out_q2.squeeze(0)
            out_q2 = self.simple_attention(out_q2)
            h00_q2 = self.nonlin(self.fc0_q2(x2))
            x_q2 = torch.cat((out_q2, h00_q2), dim=1)
            h1_q2 = self.nonlin(self.fc1_q2(x_q2))
            h2_q2 = self.fc2_q2(h1_q2)

            return h2_q1, h2_q2

    def sample_normal(self, x1, x2):
        mean, log_std = self.forward(x1, x2)
        std = log_std.exp()

        normal = Normal(mean, std)
        x_t = normal.rsample()  # for reparameterization trick (mean + std * N(0,1))
        action = torch.tanh(x_t)  # for squashed Gaussian distribution (which means that is bounded between -1 and 1)

        log_prob = normal.log_prob(x_t)
        # Enforcing Action Bound
        log_prob -= torch.log(1 - action.pow(2) + self.reparam_noise)  # done as https://arxiv.org/pdf/2007.14430.pdf
        log_prob = log_prob.sum(1, keepdim=True)

        return action, log_prob