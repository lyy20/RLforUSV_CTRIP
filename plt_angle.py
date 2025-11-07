"""
This is a script file for plotting the angle
@project: CloseAirCombat
@author: <ylf>
@date: 2024/7/19
"""

import numpy as np
import matplotlib.pyplot as plt
# plt.rcParams['font.sans-serif'] = ['SimHei']
plt.style.use('seaborn-whitegrid')
# plt.figure(figsize=(12, 6))

# AO angle
plt.figure(1)
# AO = np.loadtxt('C:/Users/11729/PycharmProjects/CloseAirCombat/assets/1v3vsBaseline.straight.A0100_AO.txt')
AO = np.loadtxt('C:/Users/11729/PycharmProjects/CloseAirCombat/assets/1v1vsBaselinemaneuver.A0100_AO.txt')
AO = AO*180/3.1415926  # rad convert to degree
plt.plot(np.arange(len(AO)), AO, '--', label='UAV1-Target1')  # color='r'
# plt.plot(np.arange(len(AO)), AO[:, 1], ':', label='UAV2-Target2')  # color='r'
# plt.plot(np.arange(len(AO)), AO[:, 2], '-.', label='UAV3-Target3')  # color='r'
plt.plot([0, len(AO)], np.array([10, 10]), 'r-', label='Heading error')
# plt.ylim([000, 1000])
plt.legend(loc='best', fontsize=12)  # loc='lower right'
plt.xlabel('Timesteps', size=12)
plt.ylabel('AO Angle/°', size=12)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
# plt.savefig('/Users/longfeiyue/Nutstore Files/Code/6_paper/figures/UAV-UAV_test_distance.pdf', dpi=500, bbox_inches='tight')
# plt.savefig('/Users/longfeiyue/Nutstore Files/Code/6_paper/figures/UAV-UAV_test_distance.png', dpi=500, bbox_inches='tight')


# ATCK angle
plt.figure(2)
# ATCK = np.loadtxt('C:/Users/11729/PycharmProjects/CloseAirCombat/assets/1v3vsBaseline.straight.A0100_ATCK.txt')
ATCK = np.loadtxt('C:/Users/11729/PycharmProjects/CloseAirCombat/assets/1v1vsBaselinemaneuver.A0100_ATCK.txt')
ATCK = ATCK*180/3.1415926  # rad convert to degree
plt.plot(np.arange(len(ATCK)), ATCK, '--', label='UAV1-Target1')  # color='r'
# plt.plot(np.arange(len(ATCK)), ATCK[:, 1], ':', label='UAV2-Target2')  # color='r'
# plt.plot(np.arange(len(ATCK)), ATCK[:, 2], '-.', label='UAV3-Target3')  # color='r'

plt.plot([0, len(ATCK)], np.array([-70, -70]), 'r-', label='Microwave angle upper')
plt.plot([0, len(ATCK)], np.array([-80, -80]), 'r-', label='Microwave angle lower')
# plt.ylim([000, 1000])
plt.legend(loc='best', fontsize=12)  # loc='lower right'
plt.xlabel('Timesteps', size=12)
plt.ylabel('ATCK Angle/°', size=12)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

# UAV-target_distance
plt.figure(3)
# dist1 = np.loadtxt('C:/Users/11729/PycharmProjects/CloseAirCombat/assets/1v3vsBaseline.straight.A0100_R.txt')
dist1 = np.loadtxt('C:/Users/11729/PycharmProjects/CloseAirCombat/assets/1v1vsBaselinemaneuver.A0100_R.txt')
plt.plot(np.arange(len(dist1)), dist1, '--', label='UAV1-Target1')  # color='r'
# plt.plot(np.arange(len(dist1)), dist1[:, 1], ':', label='UAV2-Target2')  # color='r'
# plt.plot(np.arange(len(dist1)), dist1[:, 2], '-.', label='UAV3-Target3')  # color='r'
plt.plot([0, len(dist1)], np.array([1000, 1000]), 'r-', label='Microwave distance')  # seagreen, deepskyblue
plt.legend(loc='best', fontsize=12)  # loc='lower right'
plt.xlabel('Timesteps', size=12)
plt.ylabel('Distance/m', size=12)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
# plt.savefig('/Users/longfeiyue/Nutstore Files/Code/6_paper/figures/UAV-target_test_distance.pdf', dpi=500, bbox_inches='tight')
# plt.savefig('/Users/longfeiyue/Nutstore Files/Code/6_paper/figures/UAV-target_test_distance.png', dpi=500, bbox_inches='tight')


# plt.xlabel('时间步')
# plt.ylabel('平均奖励')
# plt.title('PPO on {}'.format('SEAD-v0'))
plt.show()