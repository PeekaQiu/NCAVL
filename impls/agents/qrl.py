from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import optax
from utils.encoders import GCEncoder, encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import MLP, GCActor, GCDiscreteActor, GCIQEValue, GCMRNValue, LogParam

# 什么是拟度量（Quasimetric）
# 普通度量（Metric）: d(A, B) = d(B, A)     对称
# 拟度量（Quasimetric）: d(A, B) ≠ d(B, A)   不对称！
#
# 现实中的例子：
# - 从山脚到山顶的距离 ≠ 从山顶到山脚的距离
#   （上山难，下山容易）
#
# - 从起点到终点的"代价" ≠ 从终点到起点的"代价"
#   （逆水行舟 vs 顺水行舟）

# QRL 的关键洞察
# 状态空间中的距离应该是拟度量：
# - d(s, g) 表示"从 s 到 g 的最优代价"
# - 由于动力学约束（比如机器人关节限制），这个距离不对称



class QRLAgent(flax.struct.PyTreeNode):
    """Quasimetric RL (QRL) agent.

    This implementation supports the following variants:
    (1) Value parameterizations: IQE (quasimetric_type='iqe') and MRN (quasimetric_type='mrn').
    (2) Actor losses: AWR (actor_loss='awr') and latent dynamics-based DDPG+BC (actor_loss='ddpgbc').

    QRL with AWR only fits a quasimetric value function and an actor network. QRL with DDPG+BC fits a quasimetric value
    function, an actor network, and a latent dynamics model. The latent dynamics model is used to compute
    reparameterized gradients for the actor loss. The original implementation of QRL uses IQE and DDPG+BC.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

# ┌─────────────────────────────────────────────────────────────────────────────────────┐
    # │                           QRL VALUE LOSS 计算流程                                    │
    # ├─────────────────────────────────────────────────────────────────────────────────────┤
    # │                                                                                     │
    # │  步骤 1: 计算到随机目标的距离（负样本）                                               │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  d_neg = value(s, g_random)  # g_random 是随机采样的   │                        │
    # │  │                                                          │                        │
    # │  │  期望：d_neg 应该很大（随机目标很远）                    │                        │
    # │  │  如果 d_neg 很小 → 网络没学好，需要惩罚                  │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 2: 计算到下一状态的距离（正样本）                                                 │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  d_pos = value(s, s')  # s' 是实际下一状态              │                        │
    # │  │                                                          │                        │
    # │  │  期望：d_pos 应该很小（实际可达）                        │                        │
    # │  │  如果 d_pos 很大 → 网络没学好，需要惩罚                  │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 3: 获取对偶变量 λ（自动学习的拉格朗日乘子）                                       │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  lam = network.select('lam')()  # 一个可学习的标量     │                        │
    # │  │                                                          │                        │
    # │  │  作用：平衡两个损失的权重                               │                        │
    # │  │  lam 会被自动调整以满足约束条件                         │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 4: 计算损失（关键设计！）                                                         │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │                                                          │                        │
    # │  │  d_neg_loss = softplus(5 - d_neg/100).mean()             │                        │
    # │  │              ───────────  ───────────                    │                        │
    # │  │                  │              │                        │                        │
    # │  │              margin=5       缩放因子                    │                        │
    # │  │                                                          │                        │
    # │  │  解释：                                                   │                        │
    # │  │  - 如果 d_neg < 500: softplus 有值（惩罚）               │                        │
    # │  │  - 如果 d_neg > 500: softplus ≈ 0（不惩罚）              │                        │
    # │  │  - 目标：让 d_neg 至少大于 500                           │                        │
    # │  │                                                          │                        │
    # │  │  ─────────────────────────────────────────────────────    │                        │
    # │  │                                                          │                        │
    # │  │  d_pos_loss = relu(d_pos - 1)^2.mean()                   │                        │
    # │  │               ────  ────  ───                            │                        │
    # │  │                │     │    │                              │                        │
    # │  │              截断   margin 平方                          │                        │
    # │  │                                                          │                        │
    # │  │  解释：                                                   │                        │
    # │  │  - 如果 d_pos > 1: 惩罚 (d_pos - 1)^2                    │                        │
    # │  │  - 如果 d_pos ≤ 1: 不惩罚（relu=0）                      │                        │
    # │  │  - 目标：让 d_pos 小于 1                                 │                        │
    # │  │                                                          │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 5: 组合损失（带约束优化）                                                         │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │                                                          │                        │
    # │  │  value_loss = d_neg_loss + d_pos_loss × stop_gradient(lam)                              │
    # │  │                              ─────────────────────────  │                        │
    # │  │                                    │                     │                        │
    # │  │                          lam 不计算梯度（稳定训练）      │                        │
    # │  │                                                          │                        │
    # │  │  lam_loss = lam × (eps - stop_gradient(d_pos_loss))       │                        │
    # │  │                    ────────────────────────────────      │                        │
    # │  │                          │                               │                        │
    # │  │                    eps=0.05 是目标约束                  │                        │
    # │  │                                                          │                        │
    # │  │  解释 lam_loss：                                          │                        │
    # │  │  - 如果 d_pos_loss > eps: lam_loss 为负 → lam 减小      │                        │
    # │  │  - 如果 d_pos_loss < eps: lam_loss 为正 → lam 增大      │                        │
    # │  │  - 自动调整 lam 使得 d_pos_loss ≈ eps                   │                        │
    # │  │                                                          │                        │
    # │  │  total_loss = value_loss + lam_loss                      │                        │
    # │  │                                                          │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  反向传播更新 Value 网络和 λ                                                           │
    # └─────────────────────────────────────────────────────────────────────────────────────┘
    #
    # 损失函数的直观理解
    # 目标：学会一个"距离函数" d(s, g)
    #
    # 约束条件：
    # 1. d(s, g_random) 要大（> 500）   ← 负样本远离
    # 2. d(s, s') 要小（< 1）          ← 正样本靠近
    #
    # 可视化：
    # s ──d_pos=0.5──► s'     ✓ 好的（实际一步转移，距离小）
    # s ─────d_neg=600───► g   ✓ 好的（随机目标，距离大）
    # s ───d_pos=2.0──► s'    ✗ 不好（实际转移但预测太远）
    # s ──d_neg=100───► g     ✗ 不好（随机目标预测太近）


    def value_loss(self, batch, grad_params):
        """Compute the QRL value loss."""
        d_neg = self.network.select('value')(batch['observations'], batch['value_goals'], params=grad_params)
        d_pos = self.network.select('value')(batch['observations'], batch['next_observations'], params=grad_params)
        lam = self.network.select('lam')(params=grad_params)

        # Apply loss shaping following the original implementation.
        d_neg_loss = (100 * jax.nn.softplus(5 - d_neg / 100)).mean()
        d_pos_loss = (jax.nn.relu(d_pos - 1) ** 2).mean()

        value_loss = d_neg_loss + d_pos_loss * jax.lax.stop_gradient(lam)
        lam_loss = lam * (self.config['eps'] - jax.lax.stop_gradient(d_pos_loss))

        total_loss = value_loss + lam_loss

        return total_loss, {
            'total_loss': total_loss,
            'value_loss': value_loss,
            'lam_loss': lam_loss,
            'd_neg_loss': d_neg_loss,
            'd_neg_mean': d_neg.mean(),
            'd_neg_max': d_neg.max(),
            'd_neg_min': d_neg.min(),
            'd_pos_loss': d_pos_loss,
            'd_pos_mean': d_pos.mean(),
            'd_pos_max': d_pos.max(),
            'd_pos_min': d_pos.min(),
            'lam': lam,
        }

# ┌─────────────────────────────────────────────────────────────────────────────────────┐
    # │                        DYNAMICS LOSS 计算流程（潜在动态模型）                          │
    # ├─────────────────────────────────────────────────────────────────────────────────────┤
    # │                                                                                     │
    # │  目标：学习潜在空间中的动态模型                                                        │
    # │        Δz = dynamics(z_s, a)                                                       │
    # │        z_s' ≈ z_s + Δz                                                             │
    # │                                                                                     │
    # │  步骤 1: 获取当前和下一状态的潜在表示                                                 │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  _, z_s, z_s' = value(s, s', info=True)                │                        │
    # │  │                                                          │                        │
    # │  │  Value 网络内部编码：                                     │                        │
    # │  │  s  ──► encoder ──► z_s (latent_dim=512 维)           │                        │
    # │  │  s' ──► encoder ──► z_s'                                │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 2: 预测下一状态的潜在表示                                                       │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  pred_z_s' = z_s + dynamics([z_s, a])                   │                        │
    # │  │                                                          │                        │
    # │  │  动态模型预测潜在空间中的变化量                         │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 3: 计算预测和实际的距离（对称化）                                                 │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  dist1 = value(z_s', pred_z_s', is_phi=True)           │                        │
    # │  │  dist2 = value(pred_z_s', z_s', is_phi=True)           │                        │
    # │  │                                                          │                        │
    # │  │  dynamics_loss = (dist1 + dist2) / 2                   │                        │
    # │  │                                                          │                        │
    # │  │  对称化：                                                │                        │
    # │  │  - dist1: 从实际 z_s' 到预测 pred_z_s' 的距离          │                        │
    # │  │  - dist2: 从预测 pred_z_s' 到实际 z_s' 的距离          │                        │
    # │  │  - 取平均让训练更稳定                                   │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # └─────────────────────────────────────────────────────────────────────────────────────┘
    def dynamics_loss(self, batch, grad_params):
        """Compute the dynamics loss."""
        _, ob_reps, next_ob_reps = self.network.select('value')(
            batch['observations'], batch['next_observations'], info=True, params=grad_params
        )
        # Dynamics model predicts the delta of the next observation.
        pred_next_ob_reps = ob_reps + self.network.select('dynamics')(
            jnp.concatenate([ob_reps, batch['actions']], axis=-1), params=grad_params
        )

        dist1 = self.network.select('value')(next_ob_reps, pred_next_ob_reps, is_phi=True, params=grad_params)
        dist2 = self.network.select('value')(pred_next_ob_reps, next_ob_reps, is_phi=True, params=grad_params)
        dynamics_loss = (dist1 + dist2).mean() / 2

        return dynamics_loss, {
            'dynamics_loss': dynamics_loss,
        }

# ┌─────────────────────────────────────────────────────────────────────────────────────┐
    # │                           AWR ACTOR LOSS 计算流程                                      │
    # ├─────────────────────────────────────────────────────────────────────────────────────┤
    # │                                                                                     │
    # │  步骤 1: 计算价值（注意是负距离 = -d，越大越好）                                       │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  v = -value(s, g)   # 负距离 = 价值（越大越近）         │                        │
    # │  │  nv = -value(s', g) # 下一状态的价值                    │                        │
    # │  │  adv = nv - v       # 时序差分优势                      │                        │
    # │  │                                                          │                        │
    # │  │  和 GCIVL 相同，用 V(s') - V(s) 作为优势                │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 2-4: 标准 AWR（加权模仿学习）                                                   │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  exp_a = exp(adv × alpha)                              │                        │
    # │  │  exp_a = min(exp_a, 100)                               │                        │
    # │  │  dist = actor(s, g)                                    │                        │
    # │  │  log_prob = dist.log_prob(a)                           │                        │
    # │  │  actor_loss = -(exp_a × log_prob).mean()               │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # └─────────────────────────────────────────────────────────────────────────────────────┘

    # ┌─────────────────────────────────────────────────────────────────────────────────────┐
    # │                          DDPG+BC ACTOR LOSS 计算流程                                 │
    # ├─────────────────────────────────────────────────────────────────────────────────────┤
    # │                                                                                     │
    # │  步骤 1: Actor 输出动作                                                               │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  dist = actor(s, g)                                    │                        │
    # │  │  q_actions = clip(dist.mode() or sample(), -1, 1)       │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 2: 使用动态模型预测执行动作后的状态                                               │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  _, z_s, z_g = value(s, g, info=True)   # 获取潜在表示  │                        │
    # │  │  pred_z_s' = z_s + dynamics([z_s, q_actions])           │                        │
    # │  │                                                          │                        │
    # │  │  关键：通过动态模型，梯度可以反向传播！                  │                        │
    # │  │  （可微分路径：q_actions → dynamics → pred_z_s' → Q）  │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 3: 计算 Q 值（负的拟度量距离）                                                    │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  q = -value(pred_z_s', z_g, is_phi=True)                │                        │
    # │  │                                                          │                        │
    # │  │  含义：执行动作后，预测的下一状态离目标多远              │                        │
    # │  │  q 越大 = pred_z_s' 离 z_g 越近 = 动作越好              │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 4: 组合 Q 损失和 BC 损失                                                         │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  q_loss = -q.mean() / stop_gradient(|q|.mean() + 1e-6)   │                        │
    # │  │           ───                                        │                        │
    # │  │           负号（最小化损失 = 最大化 Q）                 │                        │
    # │  │           归一化（稳定训练）                           │                        │
    # │  │                                                          │                        │
    # │  │  bc_loss = -(alpha × log_prob(a)).mean()               │                        │
    # │  │                                                          │                        │
    # │  │  actor_loss = q_loss + bc_loss                           │                        │
    # │  │                                                          │                        │
    # │  │  含义：                                                   │                        │
    # │  │  - q_loss：选择能让预测状态靠近目标的动作               │                        │
    # │  │  - bc_loss：但不要偏离专家动作太远                      │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # └─────────────────────────────────────────────────────────────────────────────────────┘
    def actor_loss(self, batch, grad_params, rng=None):
        """Compute the actor loss (AWR or DDPG+BC)."""
        if self.config['actor_loss'] == 'awr':
            # Compute AWR loss based on V(s', g) - V(s, g).
            v = -self.network.select('value')(batch['observations'], batch['actor_goals'])
            nv = -self.network.select('value')(batch['next_observations'], batch['actor_goals'])
            adv = nv - v

            exp_a = jnp.exp(adv * self.config['alpha'])
            exp_a = jnp.minimum(exp_a, 100.0)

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
        elif self.config['actor_loss'] == 'ddpgbc':
            # Compute DDPG+BC loss based on latent dynamics model.
            assert not self.config['discrete']

            dist = self.network.select('actor')(batch['observations'], batch['actor_goals'], params=grad_params)
            if self.config['const_std']:
                q_actions = jnp.clip(dist.mode(), -1, 1)
            else:
                q_actions = jnp.clip(dist.sample(seed=rng), -1, 1)

            _, ob_reps, goal_reps = self.network.select('value')(batch['observations'], batch['actor_goals'], info=True)
            pred_next_ob_reps = ob_reps + self.network.select('dynamics')(
                jnp.concatenate([ob_reps, q_actions], axis=-1)
            )
            q = -self.network.select('value')(pred_next_ob_reps, goal_reps, is_phi=True)

            # Normalize Q values by the absolute mean to make the loss scale invariant.
            q_loss = -q.mean() / jax.lax.stop_gradient(jnp.abs(q).mean() + 1e-6)
            log_prob = dist.log_prob(batch['actions'])

            bc_loss = -(self.config['alpha'] * log_prob).mean()

            actor_loss = q_loss + bc_loss

            return actor_loss, {
                'actor_loss': actor_loss,
                'q_loss': q_loss,
                'bc_loss': bc_loss,
                'q_mean': q.mean(),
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

        if self.config['actor_loss'] == 'ddpgbc':
            dynamics_loss, dynamics_info = self.dynamics_loss(batch, grad_params)
            for k, v in dynamics_info.items():
                info[f'dynamics/{k}'] = v
        else:
            dynamics_loss = 0.0

        rng, actor_rng = jax.random.split(rng)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = value_loss + dynamics_loss + actor_loss
        return loss, info

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)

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
        ex_latents = np.zeros((ex_observations.shape[0], config['latent_dim']), dtype=np.float32)
        if config['discrete']:
            action_dim = ex_actions.max() + 1
        else:
            action_dim = ex_actions.shape[-1]

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['value'] = encoder_module()
            encoders['actor'] = GCEncoder(concat_encoder=encoder_module())

        # Define value and actor networks.
        if config['quasimetric_type'] == 'mrn':
            value_def = GCMRNValue(
                hidden_dims=config['value_hidden_dims'],
                latent_dim=config['latent_dim'],
                layer_norm=config['layer_norm'],
                encoder=encoders.get('value'),
            )
        elif config['quasimetric_type'] == 'iqe':
            value_def = GCIQEValue(
                hidden_dims=config['value_hidden_dims'],
                latent_dim=config['latent_dim'],
                dim_per_component=8,
                layer_norm=config['layer_norm'],
                encoder=encoders.get('value'),
            )
        else:
            raise ValueError(f'Unsupported quasimetric type: {config["quasimetric_type"]}')

        if config['actor_loss'] == 'ddpgbc':
            # DDPG+BC requires a latent dynamics model.
            dynamics_def = MLP(
                hidden_dims=(*config['value_hidden_dims'], config['latent_dim']),
                layer_norm=config['layer_norm'],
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

        # Define the dual lambda variable.
        lam_def = LogParam()

        network_info = dict(
            value=(value_def, (ex_observations, ex_goals)),
            actor=(actor_def, (ex_observations, ex_goals)),
            lam=(lam_def, ()),
        )
        if config['actor_loss'] == 'ddpgbc':
            network_info.update(
                dynamics=(dynamics_def, np.concatenate([ex_latents, ex_actions], axis=-1)),
            )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters.
            agent_name='qrl',  # Agent name.
            lr=3e-4,  # Learning rate.
            batch_size=1024,  # Batch size.
            actor_hidden_dims=(512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512),  # Value network hidden dimensions.
            quasimetric_type='iqe',  # Quasimetric parameterization type ('iqe' or 'mrn').
            latent_dim=512,  # Latent dimension for the quasimetric value function.
            layer_norm=True,  # Whether to use layer normalization.
            discount=0.99,  # Discount factor (unused by default; can be used for geometric goal sampling in GCDataset).
            eps=0.05,  # Margin for the dual lambda loss.
            actor_loss='ddpgbc',  # Actor loss type ('awr' or 'ddpgbc').
            alpha=0.003,  # Temperature in AWR or BC coefficient in DDPG+BC.
            const_std=True,  # Whether to use constant standard deviation for the actor.
            discrete=False,  # Whether the action space is discrete.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
            # Dataset hyperparameters.
            dataset_class='GCDataset',  # Dataset class name.
            value_p_curgoal=0.0,  # Probability of using the current state as the value goal.
            value_p_trajgoal=0.0,  # Probability of using a future state in the same trajectory as the value goal.
            value_p_randomgoal=1.0,  # Probability of using a random state as the value goal.
            value_geom_sample=True,  # Whether to use geometric sampling for future value goals.
            actor_p_curgoal=0.0,  # Probability of using the current state as the actor goal.
            actor_p_trajgoal=1.0,  # Probability of using a future state in the same trajectory as the actor goal.
            actor_p_randomgoal=0.0,  # Probability of using a random state as the actor goal.
            actor_geom_sample=False,  # Whether to use geometric sampling for future actor goals.
            gc_negative=False,  # Unused (defined for compatibility with GCDataset).
            p_aug=0.0,  # Probability of applying image augmentation.
            frame_stack=ml_collections.config_dict.placeholder(int),  # Number of frames to stack.
        )
    )
    return config

# ┌─────────────────────────────────────────────────────────────────────────────────────────┐
# │                              训 练 阶 段                                                │
# ├─────────────────────────────────────────────────────────────────────────────────────────┤
# │                                                                                         │
# │  ┌─────────────────────────────────────────────────────────────────────────────────┐  │
# │  │                              VALUE LOSS                                            │  │
# │  │                                                                                    │  │
# │  │   d_neg = value(s, g_random)      d_pos = value(s, s')                             │  │
# │  │        │                                │                                         │  │
# │  │        ▼                                ▼                                         │  │
# │  │   softplus(5-d_neg/100)           relu(d_pos-1)^2                                 │  │
# │  │        │                                │                                         │  │
# │  │        └────────┬───────────────────────┘                                         │  │
# │  │                 │                                                                 │  │
# │  │                 ▼                                                                 │  │
# │  │          total_loss = d_neg_loss + lam × d_pos_loss                               │  │
# │  │                                                                                    │  │
# │  │          lam_loss = lam × (eps - d_pos_loss)  ← 自动调整 lam                      │  │
# │  │                                                                                    │  │
# │  └────────────────────────────────────────────────────────────────────────────────────┘  │
# │                                              │                                          │
# │                                              ▼                                          │
# │  ┌─────────────────────────────────────────────────────────────────────────────────┐  │
# │  │                           DYNAMICS LOSS（仅 DDPG+BC）                             │  │
# │  │                                                                                    │  │
# │  │   z_s, z_s' = value.encoder(s, s')                                               │  │
# │  │        │                                                                           │  │
# │  │        ▼                                                                           │  │
# │  │   pred_z_s' = z_s + dynamics([z_s, a])                                             │  │
# │  │        │                                                                           │  │
# │  │        ▼                                                                           │  │
# │  │   loss = (d(z_s', pred_z_s') + d(pred_z_s', z_s')) / 2                            │  │
# │  │                                                                                    │  │
# │  └────────────────────────────────────────────────────────────────────────────────────┘  │
# │                                              │                                          │
# │                                              ▼                                          │
# │  ┌─────────────────────────────────────────────────────────────────────────────────┐  │
# │  │                              ACTOR LOSS                                            │  │
# │  │                                                                                    │  │
# │  │   AWR模式:                            DDPG+BC模式:                                │  │
# │  │                                                                                    │  │
# │  │   v = -value(s, g)                  q_actions = actor(s, g).mode()                 │  │
# │  │   nv = -value(s', g)                      │                                       │  │
# │  │   adv = nv - v                            ▼                                       │  │
# │  │        │                            pred_z_s' = z_s + dynamics(z_s, q_actions)    │  │
# │  │        ▼                                  │                                       │  │
# │  │   exp(adv × alpha)                        ▼                                       │  │
# │  │        │                            q = -value(pred_z_s', z_g)                    │  │
# │  │        ▼                                  │                                       │  │
# │  │   -(exp_a × log_prob).mean()          -(q / |q|).mean() + bc_loss                  │  │
# │  │                                                                                    │  │
# │  └────────────────────────────────────────────────────────────────────────────────────┘  │
# │                                              │                                          │
# │                                              ▼                                          │
# │                                    联合优化（Adam）                                     │
# │                                                                                         │
# └─────────────────────────────────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────────────────────────────────┐
# │                              推 理 阶 段                                                │
# ├─────────────────────────────────────────────────────────────────────────────────────────┤
# │                                                                                         │
# │   actor(s, goal) ──► 采样动作 ──► 执行 ──► 环境 ──► 新状态                             │
# │                                                                                         │
# │   （不需要 Value 网络，Actor 已经学到了好策略）                                         │
# │                                                                                         │
# └─────────────────────────────────────────────────────────────────────────────────────────┘