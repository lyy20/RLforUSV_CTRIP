import torch
import torch.nn as nn
import torch.nn.functional as f
import numpy as np
from torch.distributions.normal import Normal

LOG_SIG_MAX = 2
LOG_SIG_MIN = -20


def hidden_init(layer):
    fan_in = layer.weight.data.size()[0]
    lim = 1. / np.sqrt(fan_in)
    return (-lim, lim)

class Network(nn.Module):
    def __init__(self, input_size, hidden_in_dim, hidden_out_dim, output_dim, rnn_num_layers, rnn_hidden_size, device, actor=False, rnn=False):
        super(Network, self).__init__()

        self.device = device
        self.rnn_num_layers = rnn_num_layers
        self.rnn_hidden_size = rnn_hidden_size
        self.rnn_active = rnn
        self.aux_mul = 1
        self.actor = actor

        # RNN layers (if rnn is True)
        if self.rnn_active:
            # Recurrent NN layers (LSTM)
            self.rnn = nn.LSTM(input_size, rnn_hidden_size, rnn_num_layers, batch_first=True)
            self.aux_mul = 2

        # MLP layers
        if actor == True:
            # if self.rnn_active:
            #     self.fc0 = nn.Linear(input_size - 1, rnn_hidden_size)
            #     self.fc1 = nn.Linear(rnn_hidden_size * self.aux_mul, hidden_in_dim)
            # else:
            #     # If no RNN, directly connect input to MLP
            #     self.fc0 = nn.Linear(input_size , hidden_in_dim)
            #     self.fc1 = nn.Linear(hidden_in_dim, hidden_out_dim)
            self.fc0 = nn.Linear(input_size - 1, rnn_hidden_size)
            self.fc1 = nn.Linear(rnn_hidden_size * self.aux_mul, hidden_in_dim)
        else:
            # if self.rnn_active:
            #     self.fc0 = nn.Linear(input_size, rnn_hidden_size)
            #     self.fc1 = nn.Linear(rnn_hidden_size * self.aux_mul, hidden_in_dim)
            # else:
            #     # If no RNN, directly connect input to MLP
            #     self.fc0 = nn.Linear(input_size, hidden_in_dim)
            #     self.fc1 = nn.Linear(hidden_in_dim, hidden_out_dim)
            self.fc0 = nn.Linear(input_size, rnn_hidden_size)
            self.fc1 = nn.Linear(rnn_hidden_size * self.aux_mul, hidden_in_dim)
        # if self.rnn_active:
        #     self.fc2 = nn.Linear(hidden_in_dim, output_dim)
        # else:
        #     # If no RNN, directly connect input to MLP
        #     self.fc2 = nn.Linear(hidden_out_dim, output_dim)
        self.fc2 = nn.Linear(hidden_in_dim, output_dim)
        # 补充定义fc2_mean和fc2_std
        # if self.rnn_active:
        #     self.fc2_mean = nn.Linear(hidden_in_dim, output_dim)
        #     self.fc2_std = nn.Linear(hidden_in_dim, output_dim)
        # else:
        #     self.fc2_mean = nn.Linear(hidden_out_dim, output_dim)
        #     self.fc2_std = nn.Linear(hidden_out_dim, output_dim)
        self.fc2_mean = nn.Linear(hidden_in_dim, output_dim)
        self.fc2_std = nn.Linear(hidden_in_dim, output_dim)
        self.nonlin = f.relu  # leaky_relu
        self.nonlin_tanh = torch.tanh  # tanh

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weights for MLP layers
        self.fc0.weight.data.uniform_(*hidden_init(self.fc0))
        self.fc1.weight.data.uniform_(*hidden_init(self.fc1))
        self.fc2.weight.data.uniform_(*hidden_init(self.fc2))
        if self.rnn_active:
            # Initialize weights for RNN layers (LSTM)
            for name, param in self.rnn.named_parameters():
                if 'weight' in name:
                    nn.init.xavier_uniform_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)

    def forward(self, x1, x2):
        if self.actor:
            # return a vector of the force
            if self.rnn_active:
                # RNN
                h0 = torch.zeros(self.rnn_num_layers, x1.size(0), self.rnn_hidden_size).to(self.device)  # Initial values for RNN
                c0 = torch.zeros(self.rnn_num_layers, x1.size(0), self.rnn_hidden_size).to(self.device)  # Initial values for RNN
                out, _ = self.rnn(x1, (h0, c0))
                # out: batch_size, seq_legnth, hidden_size
                out = out[:, -1, :]
                # out: batch_size, hidden_size
                h00 = self.nonlin(self.fc0(x2))
                x = torch.cat((out, h00), dim=1)
            else:
                # Only MLP
                x = self.nonlin(self.fc0(x2))

            # MLP part
            h1 = self.nonlin(self.fc1(x))
            h2 = self.nonlin_tanh(self.fc2(h1))
            return h2

        else:
            # critic network simply outputs a number
            # Q1
            if self.rnn_active:
                # RNN
                h0_q1 = torch.zeros(self.rnn_num_layers, x1.size(0), self.rnn_hidden_size).to(self.device)  # Initial values for RNN
                c0_q1 = torch.zeros(self.rnn_num_layers, x1.size(0), self.rnn_hidden_size).to(self.device)  # Initial values for RNN
                out_q1, _ = self.rnn(x1, (h0_q1, c0_q1))
                # out: batch_size, seq_legnth, hidden_size
                out_q1 = out_q1[:, -1, :]
                # out: batch_size, hidden_size
                h00_q1 = self.nonlin(self.fc0(x2))
                x_q1 = torch.cat((out_q1, h00_q1), dim=1)
            else:
                # Only MLP
                x_q1 = self.nonlin(self.fc0(x2))

            # MLP part
            h1_q1 = self.nonlin(self.fc1(x_q1))
            h2_q1 = self.fc2(h1_q1)
            # Q2
            if self.rnn_active:
                # RNN
                h0_q2 = torch.zeros(self.rnn_num_layers, x1.size(0), self.rnn_hidden_size).to(self.device)  # Initial values for RNN
                c0_q2 = torch.zeros(self.rnn_num_layers, x1.size(0), self.rnn_hidden_size).to(self.device)  # Initial values for RNN
                out_q2, _ = self.rnn(x1, (h0_q2, c0_q2))
                # out: batch_size, seq_legnth, hidden_size
                out_q2 = out_q2[:, -1, :]
                # out: batch_size, hidden_size
                h00_q2 = self.nonlin(self.fc0(x2))
                x_q2 = torch.cat((out_q2, h00_q2), dim=1)
            else:
                # Only MLP
                x_q2 = self.nonlin(self.fc0(x2))

            # MLP part
            h1_q2 = self.nonlin(self.fc1(x_q2))
            h2_q2 = self.fc2(h1_q2)
            return h2_q1,h2_q2

    def get_log_prob(self, x1, x2, action):
        if self.actor:
            if self.rnn_active:
                # RNN
                h0 = torch.zeros(self.rnn_num_layers, x1.size(0), self.rnn_hidden_size).to(
                    self.device)  # Initial values for RNN
                c0 = torch.zeros(self.rnn_num_layers, x1.size(0), self.rnn_hidden_size).to(
                    self.device)  # Initial values for RNN
                out, _ = self.rnn(x1, (h0, c0))
                # out: batch_size, seq_legnth, hidden_size
                out = out[:, -1, :]
                # out: batch_size, hidden_size
                h00 = self.nonlin(self.fc0(x2))
                x = torch.cat((out, h00), dim=1)
            else:
                # Only MLP
                x = self.nonlin(self.fc0(x2))

            # MLP part
            h1 = self.nonlin(self.fc1(x))
            mean = self.fc2_mean(h1)
            fc2_std_output = torch.clamp(self.fc2_std(h1), min=LOG_SIG_MIN, max=LOG_SIG_MAX)
            std = f.softplus(fc2_std_output)  # 确保标准差为正
            dist = Normal(mean, std)
            log_prob = dist.log_prob(action)
            return log_prob
        else:
            raise ValueError("get_log_prob is only available for actor network")
        
    def get_distribution(self, x1, x2):
        if self.actor:
            if self.rnn_active:
                # RNN
                h0 = torch.zeros(self.rnn_num_layers, x1.size(0), self.rnn_hidden_size).to(self.device)  # Initial values for RNN
                c0 = torch.zeros(self.rnn_num_layers, x1.size(0), self.rnn_hidden_size).to(self.device)  # Initial values for RNN
                out, _ = self.rnn(x1, (h0, c0))
                # out: batch_size, seq_legnth, hidden_size
                out = out[:, -1, :]
                # out: batch_size, hidden_size
                h00 = self.nonlin(self.fc0(x2))
                x = torch.cat((out, h00), dim=1)
            else:
                # Only MLP
                x = self.nonlin(self.fc0(x2))

            # MLP part
            h1 = self.nonlin(self.fc1(x))
            mean = self.fc2_mean(h1)
            fc2_std_output = torch.clamp(self.fc2_std(h1), min=LOG_SIG_MIN, max=LOG_SIG_MAX)
            std = f.softplus(fc2_std_output)  # 确保标准差为正
            return Normal(mean, std)
        else:
            raise ValueError("get_distribution is only available for actor network")