# RLforUSV_CTRIP
<!-- <img src="https://github.com/imasmitja/RLforUTracking/blob/main/logos/RLforUTracking_logo.PNG" width="262" height="202"/> -->

we seamlessly integrate the Intrinsic Curiosity Module (ICM) into the Soft Actor Critic (SAC) framework by merging intrinsic rewards with task-oriented values, transforming ICM from an auxiliary component into an intrinsic self-motivation for agent exploration.

This is a set of tools developed to train an agen (and multiple agents) to find the optimal path to localize and track a target (and multiple targets).

The deep Reinforcement Learning (RL) algorithms implemented are:

- Deep Deterministic Policy Gradient ([DDPG](https://spinningup.openai.com/en/latest/algorithms/ddpg.html))
- Twin-Delayed DDPG ([TD3](https://spinningup.openai.com/en/latest/algorithms/td3.html))
- Soft Actor-Critic ([SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html))

The environment to train the agents is based on the [OpenAI Particle](https://github.com/openai/multiagent-particle-envs).

The main objective is to find the optimal path that an autonomous vehicle (e.g. autonomous underwater vehicles (AUV) or autonomous surface vehicles (ASV)) should follow in order to localize and track an underwater target using [range-only and single-beacon algorithms](https://journals.sagepub.com/doi/10.1177/0278364918802351). The target estimation algorithms implemented are based on:

- Least Squares (LS)
- Particle Filterse (PF)
- Extended Kalman Filter (EKF)

An example of a trained agent can be seen below.

| <img src="https://github.com/imasmitja/DRL4AUV/blob/main/trained_saca.gif" width="300" height="300"/> | <img src="https://github.com/imasmitja/DRL4AUV/blob/main/trained_sacc.gif" width="300" height="300"/> |
| --- | --- |

<sup><sub>Legend: Blue dot = agent, Black dot = target, and Red dot = predicted target position using LS</sup></sub>

## Installation Instructions
Follow the next instructions to set up a Windows computer to run the algorithms.

```
conda create -n <env-name> python=3.6
conda activate <env-name>
conda install git
conda install -c conda-forge ffmpeg
conda install -c conda-forge brotlipy
pip install gym==0.10.0
conda install pytorch==1.5.0 torchvision==0.6.0 cudatoolkit=9.2 -c pytorch
pip install tensorflow==2.1.0
pip install tensorboardX
pip install imageio --user
pip install progressbar
pip install pyglet==1.3.2
pip install cloudpickle
pip install tqdm
conda install matplotlib
```

Then type `git clone`, and paste the project URL, to clone this repository in your local computer.

```
git clone https://github.com/imasmitja/RLforUTracking
```

## Execution Instructions
Train the deep RL network:

```
python main.py <configuration file>
```

While the DRL is training you can visualize the plots on TensorBoard by:

```
tensorboard --logdir=./log/<configuration file> --host=127.0.0.1
```

Then (Run in web):

```
http://localhost:6006/
```

See a trained agent:

```
python see_trained_agent.py <configuration file>
```

Note: `<configuration file>` without extension

