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
try:
    CTIP_active = config.getboolean('hyperparam', 'CTIP_active')
except:
    # print('no CTIP_active found in config file')
    CTIP_active = False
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
    Count = 10000
    ERROR_RMSE = 0.
    ERROR = 0.
    STD = 0.
    RANGE_RMSE = 0.
    RANGE = 0.
    RANGE_STD = 0.
    MEAN_SCORE = 0.
    done_count = 0 
    for temp in range(Count):
        SCENARIO = 'tracking7.3_Test'
        # global RNN
        global SEED
        SEED = temp + 1
        # SEED = 9872
        print("本次测试种子为:",SEED)
        seeding(seed = SEED)
        # number of parallel agents
        parallel_envs = 1
        episode_length = 200
        landmark_movable = True
        movement = 'linear'
        obstacle_movable = True
        obstacle_movement = 'linear'
        random_vel = True
        #velocities in km/s
        landmark_vel = 0.0001
        max_vel = 0.0003

        pre_method = 'KM'
        # number of agents per environment
        # num_agents = 3
        # number of landmarks (or targets) per environment
        # num_landmarks = 3
        # number of obstacles per environment
        num_obstacles = 8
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
                maddpg =    MASAC(num_agents = num_agents, num_landmarks = num_landmarks,num_ob = num_ob, discount_factor=GAMMA, tau=TAU, lr_actor=LR_ACTOR, lr_critic=LR_CRITIC, weight_decay=WEIGHT_DECAY, device = DEVICE, rnn = RNN, alpha = ALPHA, automatic_entropy_tuning = AUTOMATIC_ENTROPY, dim_1=DIM_1, dim_2=DIM_2 , CTIP_active = CTIP_active)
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
        
        if PRE_TRAINED == True:
            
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
        # frames = []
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
            actions = maddpg.act(his,transpose_to_tensor(obs) , noise=0.0) 
            
            # print('actions=',actions)
            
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
        agent_color = ["#5959D9","#ff0404","#06a046","#6df744","#f83ddf","#fbff02","#ff07b4"]
        landmark_color = ["#404040","#fce300","#c92afa","#0e0d75","#3deb11","#fbff02","#ff07b4"]
        #save .gif
        # imageio.mimsave(os.path.join(gif_folder, '{}seed-{}.gif'.format(configFile,SEED)), 
        #                             frames, duration=.04)
        # # 每回合奖励得分，用于测定各回合效果
        # plt.figure(figsize=(5,5),num= "每回合奖励图")
        # plt.plot(steps,total_rewards,'bo-')
        # plt.ylabel('Rewards')
        # plt.xlabel('Steps')
        # plt.title('Trained agent (RL)')
        # # plt.title('Predefined cricumference')
        # plt.show()
        # # 总得分图
        # plt.figure(figsize=(5,5),num= "得分图")
        # plt.plot(steps,scores_list,'bo-')
        # plt.ylabel('Scores')
        # plt.xlabel('Steps')
        # plt.title('Trained agent (RL)')
        # # plt.title('Predefined cricumference')
        # plt.show()
        # # 每回合目标和智能体的速度
        # colors = ['royalblue','orangered','gold','seagreen']
        # plt.figure(figsize=(5,5),num= "速度图")
        # for i in range(num_agents):
        #     agent_xv = np.array(agent_x[i])[:-1]-np.array(agent_x[i])[1:]
        #     agent_yv = np.array(agent_y[i])[:-1]-np.array(agent_y[i])[1:]
        #     agent_v = np.sqrt(agent_xv**2 + agent_yv**2)
        #     plt.plot(steps[1:],agent_v,'bo--',  alpha=0.5,label='Agent')
        # landmark_xv = np.array(landmark_x)[:-1]-np.array(landmark_x)[1:]
        # landmark_yv = np.array(landmark_y)[:-1]-np.array(landmark_y)[1:]
        # landmark_v = np.sqrt(landmark_xv**2 + landmark_yv**2)
        # plt.plot(steps[1:],landmark_v,'k^--',alpha=0.5,label='Landmark')
        # plt.ylabel('relative velocity')
        # plt.xlabel('Steps')
        # plt.title('Trained agent (RL)')
        # # plt.title('Predefined cricumference')
        # plt.legend()
        # plt.show()
        # 运行轨迹图，以及预测图
        # plt.figure(figsize=(10,10),num= "轨迹图")
        # plt.rcParams['axes.facecolor'] = '#e6f7ff'  # 浅蓝色
        # point_turn_inch = 500
        # for i in range(num_agents):
        #     if len(landmark_x[i]) > 1:
        #         plt.plot(agent_x[i][:-1],agent_y[i][:-1],'o--',color = "#5959D9", alpha=0.5)
        #         plt.plot(agent_x[i][-1],agent_y[i][-1],'o',color = "#5959D9", markersize=agent_size[i][0] * point_turn_inch,label='Agent {}'.format(i+1))
        # for i in range(num_landmarks):
        #     if len(landmark_x[i]) > 1:
        #         plt.plot(landmark_p_x[i],landmark_p_y[i],'s--',color = "#8C0000",markersize=10,alpha=0.5,label='Landmark Predicted {}'.format(i+1))
        #         plt.plot(landmark_x[i][:-1],landmark_y[i][:-1],'k',linewidth=5, alpha=0.5)
        #         plt.plot(landmark_x[i][-1],landmark_y[i][-1],'ko', markersize=landmark_size[i][0] * point_turn_inch,label='Landmark Real {}'.format(i+1))
                
        # for i in range(num_obstacles):
        #     if i == 0:
        #         plt.plot(obstacle_x[i],obstacle_y[i],color = "#00FF80",marker = 'o',markersize=obstacle_size[i][0] * point_turn_inch, label='Obstacle')
        #     else:
        #         plt.plot(obstacle_x[i],obstacle_y[i],color = "#00FF80",marker = 'o',markersize=obstacle_size[i][0] * point_turn_inch, )

        # plt.xlabel('X position')
        # plt.ylabel('Y position')
        # # plt.title('Test 2b')
        # plt.axis('equal')
        # # plt.xlim(0.26,0.3)
        # # plt.ylim(-0.14,-0.08)
        
        # # plt.xlim(0.4,1.1)
        # # plt.ylim(-0.9,-0.3)
        # # 计算适应标记大小的图例参数
        # fontsize = 10  # 假设字体大小为10pt
        # scale_factor = 0.02  # 调整此值以获得最佳效果
        # leg = plt.legend(
        # bbox_to_anchor=(0., 0.02),
        # loc='lower left',
        # labelspacing=5,  # 垂直间距
        # handlelength=5,  # 水平间距
        # fontsize=fontsize
        # )
        # leg.get_frame().set_edgecolor('w')
        # plt.tick_params(direction='in',bottom=True,top=True,left=True,right=True,which='major',width = 0.75, length=2.5)
        # plt.tick_params(direction='in',bottom=True,top=True,left=True,right=True,which='minor',width = 0.5, length=1.5)
        # plt.grid(which='major', linestyle='-', linewidth='.8', alpha=0.4)
        # plt.grid(which='minor', linestyle='-', linewidth='.4', alpha=0.4)
        
        # # plt.title('Predefined cricumference')
        # # plt.savefig('depth_test.png',format='png', dpi=800 ,bbox_inches='tight',pad_inches = 0.02)
        # # 调用 tight_layout
        # plt.tight_layout()
        # plt.show()
        # # 每回合预测误差图
        target_error = np.sqrt((np.array(landmark_p_x)-np.array(landmark_x))**2+(np.array(landmark_p_y)-np.array(landmark_y))**2)
        # plt.figure(figsize=(5,5),num= "预测误差图")
        # plt.plot(steps,target_error,'bo-')
        # plt.hlines(rew_err_th,0,episode_length, colors='k', linestyles='--')
        # plt.ylabel('Target prediction error (RMSE)')
        # plt.xlabel('Steps')
        # plt.title('Trained agent (RL)')
        # plt.ylim(0,0.1)
        # # plt.title('Predefined cricumference')
        # plt.show()
        # print('ERROR= %.3f m; STD = %.3f m' % (np.mean(target_error), np.std(target_error)))
        ERROR += np.mean(target_error)
        STD += np.std(target_error)
        # # 每回合智能体与目标的距离
        # plt.figure(figsize=(5,5),num= "距离图")
        # for i in range(num_agents):
        #     plt.plot(steps,range_total[i],'bo-')
        # plt.hlines(rew_dis_th,0,episode_length, colors='k', linestyles='--')
        # plt.ylabel('Range')
        # plt.xlabel('Steps')
        # plt.title('Trained agent (RL)')
        # plt.grid()
        # plt.ylim(0,0.5)
        # # plt.title('Predefined cricumference')
        # plt.show()
        range_array = np.array(range_total[0][-len(range_total):])
        # print('RMSE= %.3f m; avg range = %.3f m; STD = %.3f m'% (np.sqrt(np.mean(np.abs(range_array - rew_dis_th) ** 2)),np.mean(range_array), np.std(range_array)))
        RANGE_RMSE += np.sqrt(np.mean(np.abs(range_array - rew_dis_th) ** 2))
        RANGE += np.mean(range_array)
        RANGE_STD += np.std(range_array)
        # # 存活时长
        # plt.figure(figsize=(5,5),num= "智能体存活时长图")
        # plt.plot(steps,episodes_total,'bo-')
        # plt.ylabel('Number of episodes')
        # plt.xlabel('Steps')
        # plt.title('Trained agent (RL)')
        # # plt.title('Predefined cricumference')
        # plt.show()
        
        # print('MEAN SCORE = ',scores)
        MEAN_SCORE += scores
        # print('TOTAL LAST SCORE = ',np.mean(total_rewards[::-1][:10]))
        
        # while True:
        #     a = 0
        #     break
        
        env.close()
    
    print(" 本次测试总次数为:",Count)
    print(' MEAN ERROR= %.3f m; MEAN STD = %.3f m;' % (ERROR/Count, STD/Count))
    print(' MEAN RANGE= %.3f m; RANGE RMSE= %.3f m' % (RANGE/Count, RANGE_RMSE/Count ))
    print(' MEAN SCORE = ',MEAN_SCORE/Count)
    print(" 存活率：%.3f %%" % (((Count - done_count) * 100.) / Count ))
if __name__=='__main__':
    main()
    