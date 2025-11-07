# -*- coding: utf-8 -*-
"""
Created on Thu Mar 25 20:37:13 2021

@author: Usuari

5. Watch a Smart Agent!
In the next code cell, you will load the trained weights from file to watch a smart agent!
"""
from algorithms.ppo.mappo import MAPPO
from utilities import envs
from utilities.buffer import ReplayBuffer, ReplayBuffer_SummTree
from algorithms.ddpg.maddpg import MADDPG
from algorithms.sac.masac import MASAC
from algorithms.td3.matd3_bc import MATD3_BC
from algorithms.ACLSAC.maaclsac import MAACLSAC
import torch
import numpy as np
from tensorboardX import SummaryWriter
import os
from utilities.utilities import transpose_list, transpose_to_tensor, circle_path, random_levy
import time
import copy
import matplotlib.pyplot as plt
import pickle
import sys
from configparser import ConfigParser

import random
# for saving gif
import imageio
def transform_coordinates(A, B, C):
    """将三组坐标转换到以A为X轴的新坐标系"""
    # 获取A的起始点和终点
    p0 = A[0]
    p1 = A[-1]
    
    # 计算A的原始长度
    original_length = np.linalg.norm(p1 - p0)
    
    # 计算A的方向向量（归一化）
    v = (p1 - p0) / original_length
    
    # 计算垂直于v的法向量
    if v[0] == 0 and v[1] == 0:
        # 处理特殊情况：如果v是零向量（不应该发生在匀速直线运动中）
        u = np.array([1, 0])
    else:
        # 旋转90度得到法向量
        u = np.array([-v[1], v[0]])
    
    # 构建旋转矩阵：第一行为v，第二行为u
    rotation_matrix = np.array([v, u])
    
    # 将A的起始点设为原点(0,0)
    A_centered = A - p0
    B_centered = B - p0
    C_centered = C - p0
    
    # 应用旋转变换，将A旋转到X轴
    A_transformed = np.dot(A_centered, rotation_matrix.T)
    B_transformed = np.dot(B_centered, rotation_matrix.T)
    C_transformed = np.dot(C_centered, rotation_matrix.T)
    
    # 缩放A的总长度至2
    scale_factor = 2.0 / original_length
    A_scaled = A_transformed * scale_factor
    B_scaled = B_transformed * scale_factor
    C_scaled = C_transformed * scale_factor
    
    return A_scaled, B_scaled, C_scaled, original_length, scale_factor
# Read config file argument if its necessary
if( len( sys.argv ) > 1 ):
    configFile = sys.argv[1]
else:
    configFile = 'trained_saca'
#print ('Configuration File   =  ',configFile +'.txt')

config = ConfigParser()
config.read(configFile+'.txt')

BUFFER_SIZE    = config.getint('hyperparam','BUFFER_SIZE')
BATCH_SIZE     = config.getint('hyperparam','BATCH_SIZE')
GAMMA          = config.getfloat('hyperparam','GAMMA')
TAU            = config.getfloat('hyperparam','TAU')
LR_ACTOR       = config.getfloat('hyperparam','LR_ACTOR')
LR_CRITIC      = config.getfloat('hyperparam','LR_CRITIC')
WEIGHT_DECAY   = config.getfloat('hyperparam','WEIGHT_DECAY')
CLIP_EPISILON = config.getfloat('hyperparam', 'CLIP_EPISILON')
UPDATE_EVERY   = config.getint('hyperparam','UPDATE_EVERY')
UPDATE_TIMES   = config.getint('hyperparam','UPDATE_TIMES')
SEED           = config.getint('hyperparam','SEED')
BENCHMARK      = config.getboolean('hyperparam','BENCHMARK')
EXP_REP_BUF    = config.getboolean('hyperparam','EXP_REP_BUF')
PRE_TRAINED    = config.getboolean('hyperparam','PRE_TRAINED')
#Scenario used to train the networks
SCENARIO       = config.get('hyperparam','SCENARIO')
RENDER         = config.getboolean('hyperparam','RENDER')
PROGRESS_BAR   = config.getboolean('hyperparam','PROGRESS_BAR')
RNN            = config.getboolean('hyperparam','RNN')
ICM = config.getboolean('hyperparam', 'ICM')
ICM_GAMMA = config.getfloat('hyperparam', 'ICM_GAMMA')
PPO_method = config.get('hyperparam', 'PPO_method')
HISTORY_LENGTH = config.getint('hyperparam','HISTORY_LENGTH')
DNN            = config.get('hyperparam','DNN')
START_STEPS    = config.getint('hyperparam','START_STEPS')
REWARD_WINDOWS = config.getint('hyperparam','REWARD_WINDOWS')
LANDMARK_ERROR_WINDOWS     = config.getint('hyperparam','LANDMARK_ERROR_WINDOWS')
COLLISION_OUTWORLD_WINDOWS = config.getint('hyperparam','COLLISION_OUTWORLD_WINDOWS')
ALPHA          = config.getfloat('hyperparam','ALPHA')
AUTOMATIC_ENTROPY = config.getboolean('hyperparam','AUTOMATIC_ENTROPY')
DIM_1          = config.getint('hyperparam','DIM_1')
DIM_2          = config.getint('hyperparam','DIM_2')
# number of parallel agents
parallel_envs  = config.getint('hyperparam','parallel_envs')
# number of agents per environment
num_agents     = config.getint('hyperparam','num_agents')
# number of landmarks (or targets) per environment
num_landmarks  = config.getint('hyperparam','num_landmarks')
# 障碍物的数量
num_obstacles = config.getint('hyperparam', 'num_obstacles')
# range of obsevation
ob_range = config.getfloat('hyperparam', 'ob_range')
# num of obsevation (obstacles)
num_ob = config.getint('hyperparam', 'num_ob')
landmark_depth = config.getfloat('hyperparam','landmark_depth')
landmark_movable = config.getboolean('hyperparam', 'landmark_movable')
obstacle_movable = config.getboolean('hyperparam', 'obstacle_movable')
landmark_vel = config.getfloat('hyperparam', 'landmark_vel')
movement = config.get('hyperparam', 'movement')
obstacle_movement = config.get('hyperparam', 'obstacle_movement')
pre_method        = config.get('hyperparam','pre_method')
rew_err_th       = config.getfloat('hyperparam','rew_err_th')
rew_dis_th       = config.getfloat('hyperparam','rew_dis_th')
max_range = config.getfloat('hyperparam', 'max_range')
max_current_vel = config.getfloat('hyperparam', 'max_current_vel')
range_dropping = config.getfloat('hyperparam', 'range_dropping')
# number of training episodes.
# change this to higher number to experiment. say 30000.
number_of_episodes = config.getint('hyperparam','number_of_episodes')
episode_length = config.getint('hyperparam','episode_length')
# how many episodes to save policy and gif
save_interval  = config.getint('hyperparam','save_interval')
# amplitude of OU noise
# this slowly decreases to 0
noise          = config.getfloat('hyperparam','noise')
noise_reduction= config.getfloat('hyperparam','noise_reduction')    
fol_in = int(np.random.rand()*1000)
try:
    max_vel = config.getfloat('hyperparam', 'max_vel')
    random_vel = config.getboolean('hyperparam', 'random_vel')
except:
    print('no max_vel or random_vel found in config file')
    max_vel = 0.
    random_vel = False
#Chose device
#DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") #To run the pytorch tensors on cuda GPU
DEVICE = 'cpu'

CIRCLE = False
CIRCLE_RADI = 110.

def seeding(seed=1):
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)  # as reproducibility docs
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False  # as reproducibility docs
    torch.backends.cudnn.deterministic = True  # as reproducibility docs

def main():
    global SEED
    # SEED = np.random.randint(0,10000)
    SEED_L = [9965,9965,9965,6795,6795]
    # SEED = 4057
    PRE_Episode = [200000,400000,600000,800000,1000000]
    agentX = []
    agentY = []
    landmarkX = []
    landmarkY = []
    landmark_pX = []
    landmark_pY = []
    RMSE = 0.
    STD = 0.
    MEAN_SCORE = 0.
    done_count = 0 
    for stage in range(5):
        SEED = SEED_L[stage]
        SCENARIO = 'tracking_All'
        # global RNN
        # SEED = 2658
        print("本次测试种子为:",SEED)
        seeding(seed = SEED)
        # number of parallel agents
        parallel_envs = 1
        episode_length = 100
        landmark_movable = True
        movement = 'linear'
        obstacle_movable = False
        obstacle_movement = 'linear'
        random_vel = False
        #velocities in km/s
        landmark_vel = 0.00015
        max_vel = 0.00015

        pre_method = 'KM'
        # number of agents per environment
        # num_agents = 3
        # number of landmarks (or targets) per environment
        # num_landmarks = 3
        # number of obstacles per environment
        num_obstacles = 0
        #landmark depth
        # landmark_depth = landmark_depth
        PRE_TRAINED = True
        # initialize environment
        torch.set_num_threads(parallel_envs)
        # env = envs.make_parallel_env(parallel_envs, SCENARIO, seed = SEED, num_agents=num_agents, num_landmarks=num_landmarks, landmark_depth=landmark_depth, benchmark = BENCHMARK)
        env = envs.make_parallel_env(parallel_envs, SCENARIO, seed = SEED , num_agents=num_agents, num_landmarks=num_landmarks,num_obstacles = num_obstacles,ob_range = ob_range,num_ob = num_ob, landmark_depth=landmark_depth,landmark_movable = landmark_movable,obstacle_movable = obstacle_movable, landmark_vel=landmark_vel, max_vel=max_vel,
                                    random_vel=random_vel, movement=movement, obstacle_movement=obstacle_movement, pre_method=pre_method, rew_err_th=rew_err_th, rew_dis_th=rew_dis_th,max_range=max_range,
                                    max_current_vel=max_current_vel, range_dropping=range_dropping,  benchmark = BENCHMARK)
        # initialize policy and critic
        if DNN == 'MADDPG':
                maddpg = MADDPG(num_agents = num_agents, num_landmarks = num_landmarks, discount_factor=GAMMA, tau=TAU, lr_actor=LR_ACTOR, lr_critic=LR_CRITIC, weight_decay=WEIGHT_DECAY, device = DEVICE, rnn=RNN, dim_1=DIM_1, dim_2=DIM_2)
        elif DNN == 'MATD3_BC':
                maddpg = MATD3_BC(num_agents = num_agents, num_landmarks = num_landmarks, discount_factor=GAMMA, tau=TAU, lr_actor=LR_ACTOR, lr_critic=LR_CRITIC, weight_decay=WEIGHT_DECAY, device = DEVICE, rnn=RNN, dim_1=DIM_1, dim_2=DIM_2)
        elif DNN == 'MASAC':
                maddpg =    MASAC(num_agents = num_agents, num_landmarks = num_landmarks,num_ob = num_ob, discount_factor=GAMMA, tau=TAU, lr_actor=LR_ACTOR, lr_critic=LR_CRITIC, weight_decay=WEIGHT_DECAY, device = DEVICE, rnn = RNN, alpha = ALPHA, automatic_entropy_tuning = AUTOMATIC_ENTROPY, dim_1=DIM_1, dim_2=DIM_2)
        elif DNN == 'MAACLSAC':
                maddpg =    MAACLSAC(num_agents = num_agents, num_landmarks = num_landmarks,num_obstacles = num_obstacles, discount_factor=GAMMA, tau=TAU, lr_actor=LR_ACTOR, lr_critic=LR_CRITIC, weight_decay=WEIGHT_DECAY, device = DEVICE, rnn = RNN, alpha = ALPHA, automatic_entropy_tuning = AUTOMATIC_ENTROPY, dim_1=DIM_1, dim_2=DIM_2)
        elif DNN == 'MAPPO':
            maddpg = MAPPO(num_agents=num_agents, num_landmarks=num_landmarks, landmark_depth=landmark_depth,
                        num_obstacles=num_obstacles, discount_factor=GAMMA, tau=TAU, lr_actor=LR_ACTOR,
                        lr_critic=LR_CRITIC, gamma=GAMMA, clip_epsilon=CLIP_EPISILON, device=DEVICE, rnn=RNN,icm_active= ICM,icm_gamma= ICM_GAMMA,PPO_method= PPO_method,
                        dim_1=DIM_1, dim_2=DIM_2)
        else:
            print('ERROR UNKNOWN DNN ARCHITECTURE')
        agents_reward = []
        for n in range(num_agents):
            agents_reward.append([])
        
        if PRE_TRAINED == True and PRE_Episode == 0:
            
            #New test using LSTM
            #trained_checkpoint = os.getcwd()+'/logs/' + configFile+ '/model_dir/episode' #Test SAC auto
            trained_checkpoint = 'D:/USV/logs/'+ configFile + '/model_dir/episode'  # Test SAC auto
            # RNN = True
            
            aux = torch.load(trained_checkpoint+'_last.pt')
            if DNN == 'MASAC'or DNN == 'MAHRSAC' or DNN == 'MAATLSAC':
                with open(trained_checkpoint +  '_target_entropy_last.file', "rb") as f:
                    target_entropy_aux = pickle.load(f)
                with open(trained_checkpoint +  '_log_alpha_last.file', "rb") as f:
                    log_alpha_aux = pickle.load(f)
                with open(trained_checkpoint + '_alpha_last.file', "rb") as f:
                    alpha_aux = pickle.load(f)
            for i in range(num_agents):  
                if DNN == 'MADDPG':
                    maddpg.maddpg_agent[i].actor.load_state_dict(aux[i]['actor_params'])
                    maddpg.maddpg_agent[i].critic.load_state_dict(aux[i]['critic_params'])
                elif DNN == 'MATD3_BC':
                    maddpg.matd3_bc_agent[i].actor.load_state_dict(aux[i]['actor_params'])
                    maddpg.matd3_bc_agent[i].critic.load_state_dict(aux[i]['critic_params'])
                elif DNN == 'MASAC'or DNN == 'MAHRSAC' or DNN == 'MAATLSAC':
                    if AUTOMATIC_ENTROPY:
                        maddpg.masac_agent[i].actor.load_state_dict(aux[0]['actor_params'])
                        maddpg.masac_agent[i].critic.load_state_dict(aux[0]['critic_params'])
                        # maddpg.masac_agent[i].target_critic.load_state_dict(aux[i]['target_critic_params'])
                        # maddpg.masac_agent[i].actor_optimizer.load_state_dict(aux[i]['actor_optim_params'])
                        # maddpg.masac_agent[i].critic_optimizer.load_state_dict(aux[i]['critic_optim_params'])
                        # maddpg.masac_agent[i].alpha_optimizer.load_state_dict(aux[i]['alpha_optim_params'])
                        #load agents alpha parameters
                        maddpg.masac_agent[i].target_entropy = target_entropy_aux[0]
                        maddpg.masac_agent[i].log_alpha = log_alpha_aux[0]
                        maddpg.masac_agent[i].alpha = alpha_aux[0]
                    else:
                        maddpg.masac_agent[i].actor.load_state_dict(aux[0]['actor_params'])
                        maddpg.masac_agent[i].critic.load_state_dict(aux[0]['critic_params'])
                        # maddpg.masac_agent[i].target_critic.load_state_dict(aux[i]['target_critic_params'])
                        # maddpg.masac_agent[i].actor_optimizer.load_state_dict(aux[i]['actor_optim_params'])
                        # maddpg.masac_agent[i].critic_optimizer.load_state_dict(aux[i]['critic_optim_params'])
                elif DNN == 'MAPPO':
                    # 后续需要加PPO的算法
                    maddpg.mappo_agents[i].actor.load_state_dict(aux[i]['actor_params'])
                    maddpg.mappo_agents[i].critic.load_state_dict(aux[i]['critic_params'])
                    # maddpg.mappo_agents[i].target_actor.load_state_dict(aux[i]['target_actor_params'])
                    # maddpg.mappo_agents[i].target_critic.load_state_dict(aux[i]['target_critic_params'])
                    # maddpg.mappo_agents[i].actor_optimizer.load_state_dict(aux[i]['actor_optim_params'])
                    # maddpg.mappo_agents[i].critic_optimizer.load_state_dict(aux[i]['critic_optim_params'])
                else:    
                    break
        else:
            trained_checkpoint = 'D:/USV/logs/'+ configFile + '/model_dir/episode'  # Test SAC auto
            aux = torch.load('D:/USV/logs/'+ configFile + '/model_dir/before_dir/episode{}.pt'.format(PRE_Episode[stage]))
            for i in range(num_agents):  
                if DNN == 'MADDPG':
                    maddpg.maddpg_agent[i].actor.load_state_dict(aux[i]['actor_params'])
                    maddpg.maddpg_agent[i].critic.load_state_dict(aux[i]['critic_params'])
                elif DNN == 'MATD3_BC':
                    maddpg.matd3_bc_agent[i].actor.load_state_dict(aux[i]['actor_params'])
                    maddpg.matd3_bc_agent[i].critic.load_state_dict(aux[i]['critic_params'])
                elif DNN == 'MASAC'or DNN == 'MAHRSAC' or DNN == 'MAATLSAC':
                    maddpg.masac_agent[i].actor.load_state_dict(aux[0]['actor_params'])
                    maddpg.masac_agent[i].critic.load_state_dict(aux[0]['critic_params'])
                elif DNN == 'MAPPO':
                    # 后续需要加PPO的算法
                    maddpg.mappo_agents[i].actor.load_state_dict(aux[i]['actor_params'])
                    maddpg.mappo_agents[i].critic.load_state_dict(aux[i]['critic_params'])
                    # maddpg.mappo_agents[i].target_actor.load_state_dict(aux[i]['target_actor_params'])
                    # maddpg.mappo_agents[i].target_critic.load_state_dict(aux[i]['target_critic_params'])
                    # maddpg.mappo_agents[i].actor_optimizer.load_state_dict(aux[i]['actor_optim_params'])
                    # maddpg.mappo_agents[i].critic_optimizer.load_state_dict(aux[i]['critic_optim_params'])
                else:    
                    break
        #Reset the environment
        all_obs = env.reset() 
        # flip the first two indices
        obs_roll = np.rollaxis(all_obs,1)
        obs = transpose_list(obs_roll)
        
        #Reset landmark error benchmark
        landmark_error = []
        for i in range(num_landmarks):
            landmark_error.append([])
        landmark_error_episode = []
        for i in range(num_landmarks):
            landmark_error_episode.append([])
        
        #Initialize history buffer with 0.
        obs_size = obs[0][0].size
        history = copy.deepcopy(obs)
        for n in range(parallel_envs):
            for m in range(num_agents):
                for i in range(HISTORY_LENGTH-1):
                    if i == 0:
                        history[n][m] = history[n][m].reshape(1,obs_size)*0.
                    aux = obs[n][m].reshape(1,obs_size)*0.
                    history[n][m] = np.concatenate((history[n][m],aux),axis=0)
        #Initialize action history buffer with 0.
        history_a = np.zeros([parallel_envs,num_agents,HISTORY_LENGTH,1]) #the last entry is the number of actions, here is 2 (x,y)
        
        scores = 0            
        scores_list = []    
        t = 0
        
        #save gif
        frames = []
        gif_folder = ''
        main_folder = trained_checkpoint.split('\\')
        for i in range(len(main_folder)-2):
            gif_folder += main_folder[i]
            gif_folder += '\\'
        total_rewards = []
        steps = []
        agent_x = []
        agent_y = []
        agent_size = []
        range_total = []
        for i in range(num_agents):
            agent_x.append([])
            agent_y.append([])
            agent_size.append([])
            range_total.append([])
        landmark_x = []
        landmark_y = []
        landmark_p_x = []
        landmark_p_y = []
        landmark_size = []
        for i in range(num_landmarks):
            landmark_x.append([])
            landmark_y.append([])
            landmark_p_x.append([])
            landmark_p_y.append([])
            landmark_size.append([])
        obstacle_x = []
        obstacle_y = []
        obstacle_size = []
        for i in range(num_obstacles):
            obstacle_x.append([])
            obstacle_y.append([])
            obstacle_size.append([])
        episodes = 0
        episodes_total = []
        while t<episode_length:
            # frames.append(env.render('rgb_array'))
            t +=1
            # select an action
            his = []
            for i in range(num_agents):
                his.append(torch.cat((transpose_to_tensor(history)[i],transpose_to_tensor(history_a)[i]), dim=2))
            # actions = maddpg.act(transpose_to_tensor(obs), noise=0.)       
            # actions = maddpg.act(transpose_to_tensor(history), noise=0.) 
            # if stage == 0:
            #     actions_array = np.random.uniform(-1, 1, (num_agents, parallel_envs, 1))
            # else:
            actions = maddpg.act(his, transpose_to_tensor(obs), noise=noise)
            actions_array = torch.stack(actions).detach().numpy()
            actions_for_env = np.rollaxis(actions_array,1)
            
            #cirlce path using my previous functions
            if CIRCLE == True:
                actions_for_env = circle_path(obs,CIRCLE_RADI,t) #radius of the desired agent circunference, between 50m and 1000m
            # print('actions=',actions_for_env)
            
            
            # actions_for_env = np.array([[[np.pi*2./10./0.3]]])
            # if t  > 10:
            #     actions_for_env = np.array([[[0.,0.1]]])
            # if t  > 20:
            #     actions_for_env = np.array([[[0.,0.1]]])
            # if t  > 30:
            #     actions_for_env = np.array([[[0.,0.1]]])
            # if t  > 40:
            #     actions_for_env = np.array([[[1.,0.1]]])
            
            #see a random agent
            # actions_for_env = np.array([[np.random.rand(1)*2-1]])
            beta = 1.99 #must be between 1 and 2
            # actions_for_env = random_levy(beta)
            
            # import pdb; pdb.set_trace()
            
            # send all actions to the environment
            next_obs, rewards, dones, info = env.step(actions_for_env)

            # Update history buffers
            # Add obs to the history buffer
            for n in range(parallel_envs):
                for m in range(num_agents):
                    aux = obs[n][m].reshape(1,obs_size)
                    history[n][m] = np.concatenate((history[n][m],aux),axis=0)
                    history[n][m] = np.delete(history[n][m],0,0)
            # Add actions to the history buffer
            history_a = np.concatenate((history_a,actions_for_env.reshape(parallel_envs,num_agents,1,1)),axis=2)
            history_a = np.delete(history_a,0,2)
                        
            # update the score (for each agent)
            scores += np.sum(rewards)  
            scores_list.append(scores)
            # Save values to plot later on
            total_rewards.append(np.sum(rewards))
            steps.append(t)          
            for n in range(parallel_envs):
                for m in range(num_agents):
                    agent_x[m].append(obs[n][m][2])
                    agent_y[m].append(obs[n][m][3])
                    range_total[m].append(obs[n][m][6])
                    agent_size[m].append(info[n]['n'][m][8][m])

                    landmark_x[m].append(info[n]['n'][m][1][m][0])
                    landmark_y[m].append(info[n]['n'][m][1][m][1])
                    landmark_p_x[m].append(info[n]['n'][m][6][m][0])
                    landmark_p_y[m].append(info[n]['n'][m][6][m][1])
                    landmark_size[m].append(info[n]['n'][m][8][m + num_agents])

                for i in range(num_obstacles):
                    obstacle_x[i].append(info[n]['n'][0][7][i][0])
                    obstacle_y[i].append(info[n]['n'][0][7][i][1])
                    obstacle_size[i].append(info[n]['n'][0][8][i + num_agents + num_landmarks])
                    

            # for e, inf in enumerate(info):
            #     for a in range(num_agents):
            #         agent_info[a] = np.add(agent_info[a],(inf['n'][a]))
                    
            # print ('\r\n Rewards at step %i = %.3f'%(t,scores))
            # roll over states to next time step  
            obs = next_obs     

            # print("Score: {}".format(scores))
            episodes += 1
            episodes_total.append(episodes)
            if np.any(dones):
                # print('done')
                done_count += 1
                break
                episodes = 0
                #env_wrapper line 18: env.reset(). Therefore, if you don't want an env.reset, comment this line.
                # break
        agent_color = ["#00008B","#006400","#00CCFF","#6df744","#f83ddf","#fbff02","#ff07b4"]
        landmark_color = ["#FFA500","#FF0000","#8A2BE2","#0e0d75","#3deb11","#fbff02","#ff07b4"]
        landmark_P_color = ["#FFD700","#FFC0CB","#D8BFD8","#0e0d75","#3deb11","#fbff02","#ff07b4"]
        env.close()

        agent_x_array = np.array(agent_x)
        agent_y_array = np.array(agent_y)
        agent_combined_array = np.column_stack((agent_x_array[0], agent_y_array[0]))
        landmark_x_array = np.array(landmark_x)
        landmark_y_array = np.array(landmark_y)
        landmark_combined_array = np.column_stack((landmark_x_array[0], landmark_y_array[0]))
        landmark_p_x_array = np.array(landmark_p_x)
        landmark_p_y_array = np.array(landmark_p_y)
        landmark_p_combined_array = np.column_stack((landmark_p_x_array[0], landmark_p_y_array[0]))
        landmark_combined_array_transformed, agent_combined_array_transformed, landmark_p_combined_array_transformed, original_length, scale_factor = transform_coordinates(landmark_combined_array, agent_combined_array, landmark_p_combined_array)
        # 提取所有的x坐标和y坐标
        agent_x_transformed = agent_combined_array_transformed[ :, 0].tolist()  # 形状: (num_agents, num_time_steps)
        agent_y_transformed = agent_combined_array_transformed[ :, 1].tolist()  # 形状: (num_agents, num_time_steps)
        landmark_x_transformed = landmark_combined_array_transformed[ :, 0].tolist()  # 形状: (num_agents, num_time_steps)
        landmark_y_transformed = landmark_combined_array_transformed[ :, 1].tolist()  # 形状: (num_agents, num_time_steps)
        landmark_p_x_transformed = landmark_p_combined_array_transformed[ :, 0].tolist()  # 形状: (num_agents, num_time_steps)
        landmark_p_y_transformed = landmark_p_combined_array_transformed[ :, 1].tolist()  # 形状: (num_agents, num_time_steps)

        agentX.append(agent_x_transformed)
        agentY.append(agent_y_transformed)
        landmarkX.append(landmark_x_transformed)
        landmarkY.append(landmark_y_transformed)
        landmark_pX.append(landmark_p_x_transformed)
        landmark_pY.append(landmark_p_y_transformed)

    fig, axes = plt.subplots(1, 5, figsize=(16, 3))
    # 创建组合图
    stage_l = ['a','b','c','d','e']
    # 计算每个阶段的数据
    for stage in range(5):
        # 在当前子图上绘制
        ax = axes[stage]
        # 设置黑色边框
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')
            spine.set_linewidth(1)  # 增加线宽以提高可见性
        
        # Plot target trajectory (thick black line)
        ax.plot(landmarkX[stage], landmarkY[stage], 'k-', linewidth=3, label='Target Trajectory')
        
        # Plot predicted target points (yellow dots, larger size)
        # ax.scatter(landmark_pX[stage], landmark_pY[stage], c="#ffb442", marker='o', s=60, alpha=0.7, label='Predicted Target' if stage == 0 else "")
        ax.scatter(landmark_pX[stage], landmark_pY[stage], c="#ffb442", marker='o', s=60, alpha=0.7, label='Predicted Target' )
        # Plot agent positions (blue dots, larger size)
        # ax.scatter(agentX[stage], agentY[stage], c="#0072e0", marker='o', s=60, alpha=0.7, label='Agent Position' if stage == 0 else "")
        ax.scatter(agentX[stage], agentY[stage], c="#0072e0", marker='o', s=60, alpha=0.5, label='Agent Position')
        # Add title
        ax.set_title(stage_l[stage],fontsize=18)
        
        # Remove tick labels and grid but keep the frame
        # ax.set_xticks([])
        # ax.set_yticks([])
        ax.set_xticklabels([])  # 隐藏x轴数字
        ax.set_yticklabels([])  # 隐藏y轴数字
        # 调整底部和左侧坐标轴边框，使其与数据范围对齐（不突出）
        # ax.spines['bottom'].set_bounds(-1, 3)  # x轴范围限制在数据最小值和最大值
        # ax.spines['left'].set_bounds(-3, 3)    # y轴范围限制在数据最小值和最大值
        # 设置网格线（更密集且柔和）
        ax.grid(True, linestyle='--', color='lightgray', alpha=0.7, linewidth=0.5)

        # Set axis limits
        ax.set_xlim(min(landmarkX[stage])-1, max(landmarkX[stage])+1)
        ax.set_ylim(min(landmarkY[stage])-3, max(landmarkY[stage])+3)

        
    # 只在第一张图显示图例
    axes[0].legend(loc='upper right')
    # axes[1].legend(loc='upper right')
    # axes[2].legend(loc='upper right')
    # axes[3].legend(loc='upper right')
    # axes[4].legend(loc='upper right')
    plt.tight_layout()
    plt.show()
    # print("本次测试总次数为:",Count)
    # print('RMSE= %.3f m; STD = %.3f m' % (RMSE/Count, STD/Count))
    # print('MEAN SCORE = ',MEAN_SCORE/Count)
    # print("存活率：%.3f %%" % (((Count - done_count) * 100.) / Count ))
if __name__=='__main__':
    main()
    