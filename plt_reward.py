# 画图

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# plt.rcParams['font.sans-serif'] = ['SimHei']
plt.style.use('seaborn-whitegrid')
plt.figure()
# plt.figure(figsize=(12, 6))

# 1
plt.figure(1)
reward1 = pd.read_csv('/Users/longfeiyue/Nutstore Files/Code/6_paper/data/reward/run_fmasac_vdn_s_seed463554384_target_tracking_3a_2022-10-25 12_07_57.438508-tag-return_mean.csv')
# reward11 = pd.read_csv('/Users/longfeiyue/Nutstore Files/Code/6_paper/data/reward/run_fmasac_vdn_s_seed463554384_target_tracking_3a_2022-10-25 12_07_57.438508-tag-test_return_mean.csv')
reward11 = pd.read_csv('/Users/longfeiyue/Nutstore Files/Code/6_paper/data/reward/run_fmasac_vdn_s_seed637754344_target_tracking_3a_2022-11-10 17_54_06.042425-tag-return_mean.csv')
reward2 = pd.read_csv('/Users/longfeiyue/Nutstore Files/Code/6_paper/data/reward/run_masac_seed860846073_target_tracking_3a_2022-11-10 13_20_22.144172-tag-return_mean.csv')
reward22 = pd.read_csv('/Users/longfeiyue/Nutstore Files/Code/6_paper/data/reward/run_masac_seed51548389_target_tracking_3a_2022-11-10 17_55_13.737705-tag-return_mean.csv')
reward3 = pd.read_csv('/Users/longfeiyue/Nutstore Files/Code/6_paper/data/reward/run_mappo_seed292830885_target_tracking_3a_2022-11-10 13_22_17.962270-tag-return_mean.csv')
reward33 = pd.read_csv('/Users/longfeiyue/Nutstore Files/Code/6_paper/data/reward/run_mappo_seed191650426_target_tracking_3a_2022-11-10 20_43_20.994520-tag-return_mean.csv')
reward4 = pd.read_csv('/Users/longfeiyue/Nutstore Files/Code/6_paper/data/reward/run_maddpg_seed490750993_target_tracking_3a_2022-11-10 13_21_51.693650-tag-return_mean.csv')
reward44 = pd.read_csv('/Users/longfeiyue/Nutstore Files/Code/6_paper/data/reward/run_maddpg_seed234058040_target_tracking_3a_2022-11-10 20_42_57.727904-tag-return_mean.csv')

reward1['Value'] = reward1['Value']/40
reward11['Value'] = reward11['Value']/40
reward2['Value'] = reward2['Value']/40
reward22['Value'] = reward22['Value']/40
reward3['Value'] = reward3['Value']/40
reward33['Value'] = reward33['Value']/40
reward4['Value'] = reward4['Value']/40
reward44['Value'] = reward44['Value']/40

# plt.plot(reward1['Step']/1e6, reward1['Value'], 'r', label='FMASAC')  # color='r'
# plt.plot(reward2['Step']/1e6, reward2['Value'], '', label='MASAC')
# plt.plot(reward3['Step']/1e6, reward3['Value'], '', label='MAPPO')
# plt.plot(reward4['Step']/1e6, reward4['Value'], '', label='MADDPG')
from scipy import signal
# plt.plot(reward1['Step']/1e6, signal.savgol_filter(reward1['Value'], 11, 1), '', label='FMASAC')  # 只是平滑，还得跑两次，求均值

# plt.plot(reward1['Step']/1e6, (reward1['Value']+reward11['Value'])/2, '', alpha=0.9, label='FMASAC')  # color='r'
plt.plot(reward1['Step']/1e6, signal.savgol_filter((reward1['Value']+reward11['Value'])/2, 11, 1), 'r', alpha=1, label='FMASAC')  # color='r'
plt.fill_between(reward1['Step']/1e6, signal.savgol_filter(reward1['Value'], 11, 1), signal.savgol_filter(reward11['Value'], 11, 1), color='r', alpha=0.3)  # color='b',
# plt.fill_between(reward1['Step']/1e6, reward1['Value'], reward11['Value'], color='r', alpha=0.15)  # color='b',

# plt.plot(reward2['Step']/1e6, (reward2['Value']+reward22['Value'])/2, '', alpha=0.9, label='MASAC')
plt.plot(reward2['Step']/1e6, signal.savgol_filter((reward2['Value']+reward22['Value'])/2, 11, 1), '', alpha=1, label='MASAC')
plt.fill_between(reward2['Step']/1e6, signal.savgol_filter(reward2['Value'], 11, 1), signal.savgol_filter(reward22['Value'], 11, 1), alpha=0.4)
# plt.fill_between(reward2['Step']/1e6, reward2['Value'], reward22['Value'], alpha=0.2)

# plt.plot(reward3['Step']/1e6, (reward3['Value']+reward33['Value'])/2, '', alpha=0.9, label='MAPPO')
plt.plot(reward3['Step']/1e6, signal.savgol_filter((reward3['Value']+reward33['Value'])/2, 11, 1), '', alpha=1, label='MAPPO')
plt.fill_between(reward3['Step']/1e6, signal.savgol_filter(reward3['Value'], 11, 1), signal.savgol_filter(reward33['Value'], 11, 1), alpha=0.4)
# plt.fill_between(reward3['Step']/1e6, reward3['Value'], reward33['Value'], alpha=0.2)

# plt.plot(reward4['Step']/1e6, (reward4['Value']+reward44['Value'])/2, '', alpha=0.9, label='MADDPG')
plt.plot(reward4['Step']/1e6, signal.savgol_filter((reward4['Value']+reward44['Value'])/2, 11, 1), '', alpha=1, label='MADDPG')
plt.fill_between(reward4['Step']/1e6, signal.savgol_filter(reward4['Value'], 11, 1), signal.savgol_filter(reward44['Value'], 11, 1), alpha=0.5)
# plt.fill_between(reward4['Step']/1e6, reward4['Value'], reward44['Value'], alpha=0.5)
# print(((reward1['Value']+reward11['Value'])/2).mean(), ((reward1['Value']+reward11['Value'])/2)[200:].std())  # 172.58744176633314 1.101572374875211
# print(((reward2['Value']+reward22['Value'])/2).mean(), ((reward2['Value']+reward22['Value'])/2)[200:].std())  # 144.46935358609167 18.838930691171246
# print(((reward3['Value']+reward33['Value'])/2).mean(), ((reward3['Value']+reward33['Value'])/2)[200:].std())  # 160.51167922143196 1.1361429787441797
# print(((reward4['Value']+reward44['Value'])/2).mean(), ((reward4['Value']+reward44['Value'])/2)[200:].std())  # 54.19484865890582 8.004318773311445



plt.legend(loc='best', fontsize=12)  # loc='lower right', 14
plt.xlabel('Steps(1e6)', size=12)
plt.ylabel('Reward', size=12)  # Mean Return
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.savefig('/Users/longfeiyue/Nutstore Files/Code/6_paper/figures/Mean_return2.pdf', dpi=500, bbox_inches='tight')
plt.savefig('/Users/longfeiyue/Nutstore Files/Code/6_paper/figures/Mean_return2.png', dpi=500, bbox_inches='tight')
# plt.plot(record_dfs['steps'], record_dfs['reward_smooth'], label='smoothed reward')
# plt.fill_between(record_dfs[stopsteps]['steps'], record_dfs[stopsteps]['reward_mean']+20 - record_dfs[stopsteps]['reward_std'], record_dfs[stopsteps]['reward_mean']+20 + record_dfs[stopsteps]['reward_std'], color='b', alpha=0.2)

# 2
plt.figure(2)
plt.plot(reward11['Wall time']-reward11['Wall time'][0], reward11['Value'], 'r', label='FMASAC')  # color='r'
plt.plot(reward22['Wall time']-reward22['Wall time'][0], reward22['Value'], '', label='MASAC')
plt.plot(reward33['Wall time']-reward33['Wall time'][0], reward33['Value'], '', label='MAPPO')
plt.plot(reward44['Wall time']-reward44['Wall time'][0], reward44['Value'], '', label='MADDPG')

plt.legend(loc='best', fontsize=12)  # loc='lower right'
plt.xlabel('Time(s)', size=12)
plt.ylabel('Reward', size=12)  # Mean Return
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.savefig('/Users/longfeiyue/Nutstore Files/Code/6_paper/figures/Mean_return_wall_time2.pdf', dpi=500, bbox_inches='tight')


# plt.plot(reward1['Step']/1e6, (reward1['Value']+reward11['Value'])/2, '', alpha=0.9, label='FMASAC')  # color='r'
plt.plot(reward1['Step']/1e6, signal.savgol_filter((reward1['Value']+reward11['Value'])/2, 11, 1), 'r', alpha=1, label='FMASAC')  # color='r'
plt.fill_between(reward1['Step']/1e6, signal.savgol_filter(reward1['Value'], 11, 1), signal.savgol_filter(reward11['Value'], 11, 1), color='r', alpha=0.4)  # color='b',
# plt.fill_between(reward1['Step']/1e6, reward1['Value'], reward11['Value'], color='r', alpha=0.15)  # color='b',

# plt.plot(reward2['Step']/1e6, (reward2['Value']+reward22['Value'])/2, '', alpha=0.9, label='MASAC')
plt.plot(reward5['Step']/1e6, signal.savgol_filter((reward5['Value']+reward55['Value'])/2, 11, 1), '', alpha=1, label='FMASAC_Fixed_'+chr(945))
plt.fill_between(reward5['Step']/1e6, signal.savgol_filter(reward5['Value'], 11, 1), signal.savgol_filter(reward55['Value'], 11, 1), alpha=0.4)
# plt.fill_between(reward5['Step']/1e6, reward5['Value'], reward55['Value'], alpha=0.2)

# plt.plot(reward3['Step']/1e6, (reward3['Value']+reward33['Value'])/2, '', alpha=0.9, label='MAPPO')
plt.plot(reward6['Step']/1e6, signal.savgol_filter((reward6['Value']+reward66['Value'])/2, 11, 1), '', alpha=1, label='FMASAC_NoSER')
plt.fill_between(reward6['Step']/1e6, signal.savgol_filter(reward6['Value'], 11, 1), signal.savgol_filter(reward66['Value'], 11, 1), alpha=0.5)
# plt.fill_between(reward6['Step']/1e6, reward6['Value'], reward66['Value'], alpha=0.5)

plt.legend(loc='best', fontsize=12)  # loc='lower right'
plt.xlabel('Steps(1e6)', size=12)
plt.ylabel('Reward', size=12)  # Mean Return
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.savefig('/Users/longfeiyue/Nutstore Files/Code/6_paper/figures/Mean_return_ablations2.pdf', dpi=500, bbox_inches='tight')
plt.savefig('/Users/longfeiyue/Nutstore Files/Code/6_paper/figures/Mean_return_ablations2.png', dpi=500, bbox_inches='tight')

# plt.xlabel('时间步')
# plt.ylabel('平均奖励')
# plt.title('PPO on {}'.format('SEAD-v0'))
plt.show()