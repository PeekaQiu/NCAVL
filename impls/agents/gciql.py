import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.encoders import GCEncoder, encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCActor, GCDiscreteActor, GCDiscreteCritic, GCValue


class GCIQLAgent(flax.struct.PyTreeNode):
    """Goal-conditioned implicit Q-learning (GCIQL) agent.

    This implementation supports both AWR (actor_loss='awr') and DDPG+BC (actor_loss='ddpgbc') for the actor loss.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def expectile_loss(adv, diff, expectile):   # 这是 IQL 的核心数学工具——Expectile Loss， expectile=0.9 意味着：我们更关注高估的部分（给正误差 90% 权重，负误差 10% 权重）
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**2)

    def value_loss(self, batch, grad_params):
        """Compute the IQL value loss."""
        q1, q2 = self.network.select('target_critic')(batch['observations'], batch['value_goals'], batch['actions']) # 从（target_critic）网络获取两个 Q 值估计
        q = jnp.minimum(q1, q2)     # 取 minimum 是为了悲观估计（防止高估，这是 Twin Delayed Deep Deterministic 的技巧）
        v = self.network.select('value')(batch['observations'], batch['value_goals'], params=grad_params) # v：Value 网络预测的"在这个状态-目标下，平均能拿多少回报"
        value_loss = self.expectile_loss(q - v, q - v, self.config['expectile']).mean() # q - v：这就是优势函数（Advantage）的近似, 用 expectile loss 让 V 逼近 Q 的某个分位数（默认 0.9，即较乐观估计）

        return value_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
        }

    def critic_loss(self, batch, grad_params):
        """Compute the IQL critic loss."""
        next_v = self.network.select('value')(batch['next_observations'], batch['value_goals'])
        q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v # 标准的贝尔曼方程, masks 是 0/1 标记（1表示未结束，0表示结束了)

        q1, q2 = self.network.select('critic')(
            batch['observations'], batch['value_goals'], batch['actions'], params=grad_params
        )
        critic_loss = ((q1 - q) ** 2 + (q2 - q) ** 2).mean() # 两个 Critic 网络分别预测 Q 值, 损失是均方误差（让预测的 Q 接近目标 Q）

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    def actor_loss(self, batch, grad_params, rng=None):
        """Compute the actor loss (AWR or DDPG+BC)."""
        if self.config['actor_loss'] == 'awr': # Advantage Weighted Regression
            # AWR loss.
            v = self.network.select('value')(batch['observations'], batch['actor_goals'])
            q1, q2 = self.network.select('critic')(batch['observations'], batch['actor_goals'], batch['actions'])
            q = jnp.minimum(q1, q2)
            adv = q - v # 计算优势函数：adv = Q(s,a,g) - V(s,g), 优势 > 0：这个动作比平均水平好

            exp_a = jnp.exp(adv * self.config['alpha']) # 把优势变成权重, 优势大的动作权重极大(模仿得更用力)，优势小的动作权重极小
            exp_a = jnp.minimum(exp_a, 100.0) # 裁剪到 100 防止爆炸

            dist = self.network.select('actor')(batch['observations'], batch['actor_goals'], params=grad_params)
            log_prob = dist.log_prob(batch['actions'])

            actor_loss = -(exp_a * log_prob).mean()

            actor_info = {
                'actor_loss': actor_loss,
                'adv': adv.mean(),
                'bc_log_prob': log_prob.mean(),
            }
            if not self.config['discrete']:
                actor_info.update(
                    {
                        'mse': jnp.mean((dist.mode() - batch['actions']) ** 2),
                        'std': jnp.mean(dist.scale_diag),
                    }
                )

            return actor_loss, actor_info
        elif self.config['actor_loss'] == 'ddpgbc': # 只支持连续动作空间
            # DDPG+BC loss.
            assert not self.config['discrete']

            dist = self.network.select('actor')(batch['observations'], batch['actor_goals'], params=grad_params)
            if self.config['const_std']: # 取分布的均值（mode）或采样作为执行动作
                q_actions = jnp.clip(dist.mode(), -1, 1)
            else:
                q_actions = jnp.clip(dist.sample(seed=rng), -1, 1)
            q1, q2 = self.network.select('critic')(batch['observations'], batch['actor_goals'], q_actions)
            q = jnp.minimum(q1, q2)

            # Normalize Q values by the absolute mean to make the loss scale invariant.
            q_loss = -q.mean() / jax.lax.stop_gradient(jnp.abs(q).mean() + 1e-6)
            log_prob = dist.log_prob(batch['actions'])

            bc_loss = -(self.config['alpha'] * log_prob).mean()

            actor_loss = q_loss + bc_loss

            return actor_loss, {
                'actor_loss': actor_loss,
                'q_loss': q_loss, # 让 Actor 选择高 Q 值的动作（探索）
                'bc_loss': bc_loss, # 让 Actor 也模仿专家动作（防止走偏）
                'q_mean': q.mean(), # 两者结合：既探索好的动作，又不偏离专家太远
                'q_abs_mean': jnp.abs(q).mean(),
                'bc_log_prob': log_prob.mean(),
                'mse': jnp.mean((dist.mode() - batch['actions']) ** 2),
                'std': jnp.mean(dist.scale_diag),
            }
        else:
            raise ValueError(f'Unsupported actor loss: {self.config["actor_loss"]}')

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        value_loss, value_info = self.value_loss(batch, grad_params)
        for k, v in value_info.items():
            info[f'value/{k}'] = v

        critic_loss, critic_info = self.critic_loss(batch, grad_params)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        rng, actor_rng = jax.random.split(rng)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = value_loss + critic_loss + actor_loss # 三个网络一起训练，损失相加
        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the actor."""
        dist = self.network.select('actor')(observations, goals, temperature=temperature)
        actions = dist.sample(seed=seed)
        if not self.config['discrete']:
            actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions. In discrete-action MDPs, this should contain the maximum action value.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_goals = ex_observations
        if config['discrete']:
            action_dim = ex_actions.max() + 1
        else:
            action_dim = ex_actions.shape[-1]

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['value'] = GCEncoder(concat_encoder=encoder_module())
            encoders['critic'] = GCEncoder(concat_encoder=encoder_module())
            encoders['actor'] = GCEncoder(concat_encoder=encoder_module())

        # Define value and actor networks.
        value_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            ensemble=False,
            gc_encoder=encoders.get('value'),
        )

        if config['discrete']:
            critic_def = GCDiscreteCritic(
                hidden_dims=config['value_hidden_dims'],
                layer_norm=config['layer_norm'],
                ensemble=True,
                gc_encoder=encoders.get('critic'),
                action_dim=action_dim,
            )
        else:
            critic_def = GCValue(
                hidden_dims=config['value_hidden_dims'],
                layer_norm=config['layer_norm'],
                ensemble=True,
                gc_encoder=encoders.get('critic'),
            )

        if config['discrete']:
            actor_def = GCDiscreteActor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                gc_encoder=encoders.get('actor'),
            )
        else:
            actor_def = GCActor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                state_dependent_std=False,
                const_std=config['const_std'],
                gc_encoder=encoders.get('actor'),
            )

        network_info = dict(
            value=(value_def, (ex_observations, ex_goals)),
            critic=(critic_def, (ex_observations, ex_goals, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_goals, ex_actions)),
            actor=(actor_def, (ex_observations, ex_goals)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network_params
        params['modules_target_critic'] = params['modules_critic']

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters.
            agent_name='gciql',  # Agent name.
            lr=3e-4,  # Learning rate.
            batch_size=1024,  # Batch size.
            actor_hidden_dims=(512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            expectile=0.9,  # IQL expectile.
            actor_loss='ddpgbc',  # Actor loss type ('awr' or 'ddpgbc').
            alpha=0.3,  # Temperature in AWR or BC coefficient in DDPG+BC.
            const_std=True,  # Whether to use constant standard deviation for the actor.
            discrete=False,  # Whether the action space is discrete.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
            # Dataset hyperparameters.
            dataset_class='GCDataset',  # Dataset class name.
            value_p_curgoal=0.2,  # Probability of using the current state as the value goal.
            value_p_trajgoal=0.5,  # Probability of using a future state in the same trajectory as the value goal.
            value_p_randomgoal=0.3,  # Probability of using a random state as the value goal.
            value_geom_sample=True,  # Whether to use geometric sampling for future value goals.
            actor_p_curgoal=0.0,  # Probability of using the current state as the actor goal.
            actor_p_trajgoal=1.0,  # Probability of using a future state in the same trajectory as the actor goal.
            actor_p_randomgoal=0.0,  # Probability of using a random state as the actor goal.
            actor_geom_sample=False,  # Whether to use geometric sampling for future actor goals.
            gc_negative=True,  # Whether to use '0 if s == g else -1' (True) or '1 if s == g else 0' (False) as reward.
            p_aug=0.0,  # Probability of applying image augmentation.
            frame_stack=ml_collections.config_dict.placeholder(int),  # Number of frames to stack.
        )
    )
    return config

# 训练阶段：
# ┌─────────────────────────────────────────────────────────────────┐
# │  1. 采样一批离线数据 (obs, action, reward, next_obs, goal)       │
# │  2. 计算 Value 损失：让 V 逼近乐观的 Q 估计                       │
# │     V(s,g) ≈ expectile_0.9(Q(s,a,g))                           │
# │  3. 计算 Critic 损失：贝尔曼方程                                  │
# │     Q(s,a,g) = r + γ × V(s',g)                                 │
# │  4. 计算 Actor 损失（两种模式）：                                │
# │     - AWR: 根据优势加权模仿 让Actor 尽可能模仿那些 w 较大的动作（即：比平均水平更好的动作）                                      │
# │     - DDPG+BC: 最大化Q + 模仿专家                         直接最大化 Q，同时加上一个行为克隆 (BC) 惩罚项，防止动作偏离数据集太远        │
# │  5. 软更新目标 Critic                                            │
# │  6. 重复 1-5                                                    │
# └─────────────────────────────────────────────────────────────────┘
#
# 推理阶段：
# ┌─────────────────────────────────────────────────────────────────┐
# │  与 GCBC 相同：Actor 接收 (obs, goal) → 输出动作分布 → 采样动作 │
# └─────────────────────────────────────────────────────────────────┘

# Value: 学会评估"在这个状态下，平均能拿多少分"（乐观估计）
#        ↓
# Critic: 学会评估"执行某个具体动作能拿多少分"
#        ↓
# Actor:  学会选择"分数高的动作"，同时不完全偏离专家做法


#                     ┌─────────────────────────────────────────────────────────────┐
#                     │                         训练流程                              │
#                     └─────────────────────────────────────────────────────────────┘
#
# ┌─────────────┐    ┌──────────────────────────────────────────────────────────────┐
# │   输入数据   │    │  batch['observations']                                       │
# │             │    │  batch['value_goals'] 或 batch['actor_goals']              │
# │             │    │  batch['actions']                                            │
# │             │    │  batch['rewards']                                            │
# │             │    │  batch['next_observations']                                  │
# └──────┬──────┘    └──────────────────────────────────────────────────────────────┘
#        │
#        ▼
# ┌─────────────┐     ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
# │   Value     │◄────│  第1步:计算  │      │              │      │              │
# │   网络      │     │  value_loss  │      │              │      │              │
# │             │     │              │      │              │      │              │
# │ V(s,g) ≈    │     │  目标:让V学会│      │              │      │              │
# │ expectile   │     │  估计乐观回报│      │              │      │              │
# │ of Q(s,a,g) │     │              │      │              │      │              │
# └──────┬──────┘     └──────────────┘      │              │      │              │
#        │                                   │              │      │              │
#        │ 提供 V(s',g)                      │              │      │              │
#        │ 用于贝尔曼方程                    │              │      │              │
#        ▼                                   │              │      │              │
# ┌─────────────┐     ┌──────────────┐       │              │      │              │
# │   Critic    │◄────│  第2步:计算  │       │              │      │              │
# │   网络      │     │  critic_loss │       │              │      │              │
# │             │     │              │       │              │      │              │
# │ Q(s,a,g) =  │     │  目标:Q = r +│◄──────┘              │      │              │
# │ r + γV(s')  │     │  γ × V(s')   │                      │      │              │
# └──────┬──────┘     └──────────────┘                      │      │              │
#        │                                                  │      │              │
#        │ 提供 Q(s,a,g) 用于计算优势                       │      │              │
#        ▼                                                  │      │              │
# ┌─────────────┐     ┌──────────────┐      ┌──────────────┐      │              │
# │    Actor    │◄────│  第3步:计算  │      │              │      │              │
# │    网络     │     │  actor_loss  │      │              │      │              │
# │             │     │              │      │              │      │              │
# │  AWR模式:   │     │  AWR:根据    │      │  优势 =      │      │              │
# │  模仿加权    │     │  优势加权模仿│◄─────│  Q(s,a,g)    │      │              │
# │  高优势动作  │     │              │      │  - V(s,g)    │      │              │
# │             │     │  DDPG+BC:    │      │              │      │              │
# │  DDPG+BC:   │     │  最大化Q +   │      │              │      │              │
# │  Q最大化+模仿│     │  模仿专家   │      │              │      │              │
# └─────────────┘     └──────────────┘      └──────────────┘      └──────────────┘
#
#                     ┌─────────────────────────────────────────────────────────────┐
#                     │                         推理流程                              │
#                     └─────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────────────────────────┐
# │                                                                                 │
# │   ┌──────────┐         ┌──────────┐         ┌──────────┐                         │
# │   │  观察    │────────►│  Actor   │────────►│  动作    │                         │
# │   │  obs     │         │  网络    │         │  action  │                         │
# │   └──────────┘         └──────────┘         └──────────┘                         │
# │                           ▲                                                    │
# │                           │                                                    │
# │                      ┌──────────┐                                               │
# │                      │  目标    │                                               │
# │                      │  goal    │                                               │
# │                      └──────────┘                                               │
# │                                                                                 │
# │   注意:推理时只用Actor！Value和Critic只在训练时用于计算损失和改进Actor          │
# │                                                                                 │
# └─────────────────────────────────────────────────────────────────────────────────┘