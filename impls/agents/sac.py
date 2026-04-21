import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCActor, GCValue, LogParam


class SACAgent(flax.struct.PyTreeNode):
    """Soft actor-critic (SAC) agent."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

# ┌─────────────────────────────────────────────────────────────────────────────────────┐
    # │                           SAC CRITIC LOSS 计算流程                                   │
    # ├─────────────────────────────────────────────────────────────────────────────────────┤
    # │                                                                                     │
    # │  步骤 1: Actor 采样下一状态的动作                                                     │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  next_dist = actor(s')    # 在下一状态输出分布          │                        │
    # │  │  next_actions, next_log_probs = sample_and_log_prob()   │                        │
    # │  │                                                          │                        │
    # │  │  注意：SAC 用 Actor 自己的策略采样，不是专家数据！       │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 2: 目标 Critic 评估下一动作的价值                                                 │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  next_qs = target_critic(s', next_actions)              │                        │
    # │  │  next_q = min(next_qs) 或 mean(next_qs)                  │                        │
    # │  │                                                          │                        │
    # │  │  双 Q 网络（ensemble=True）：                           │                        │
    # │  │  - 两个 Critic 分别输出 Q1, Q2                          │                        │
    # │  │  - 取 min 防止过估计（Clipped Double Q-Learning）       │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 3: 计算软贝尔曼目标（关键！包含熵）                                             │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  target_q = r + γ × mask × next_q                       │                        │
    # │  │              - γ × mask × next_log_probs × α            │                        │
    # │  │                   ───────────────────────────            │                        │
    # │  │                            │                            │                        │
    # │  │                      熵奖励项！                         │                        │
    # │  │                                                          │                        │
    # │  │  解释：                                                   │                        │
    # │  │  - next_log_probs < 0（对数概率总是负的）                │                        │
    # │  │  - -next_log_probs = 熵（越大表示动作越随机）           │                        │
    # │  │  - α × 熵 = 探索奖励                                    │                        │
    # │  │  - target_q 包含"未来奖励 + 未来探索价值"              │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 4: 当前 Critic 评估                                                             │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  q = critic(s, a)  # 评估实际采取的动作                 │                        │
    # │  │  critic_loss = (q - target_q)^2.mean()                  │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  反向传播更新 Critic 参数                                                              │
    # └─────────────────────────────────────────────────────────────────────────────────────┘
    def critic_loss(self, batch, grad_params, rng):
        """Compute the SAC critic loss."""
        next_dist = self.network.select('actor')(batch['next_observations'])
        next_actions, next_log_probs = next_dist.sample_and_log_prob(seed=rng)

        next_qs = self.network.select('target_critic')(batch['next_observations'], actions=next_actions)
        if self.config['min_q']:
            next_q = jnp.min(next_qs, axis=0)
        else:
            next_q = jnp.mean(next_qs, axis=0)

        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_q
        target_q = target_q - self.config['discount'] * batch['masks'] * next_log_probs * self.network.select('alpha')()

        q = self.network.select('critic')(batch['observations'], actions=batch['actions'], params=grad_params)
        critic_loss = jnp.square(q - target_q).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

# ┌─────────────────────────────────────────────────────────────────────────────────────┐
    # │                           SAC ACTOR LOSS 计算流程                                    │
    # ├─────────────────────────────────────────────────────────────────────────────────────┤
    # │                                                                                     │
    # │  步骤 1: Actor 输出动作分布                                                           │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  dist = actor(s)                                          │                        │
    # │  │  actions, log_probs = sample_and_log_prob()              │                        │
    # │  │                                                          │                        │
    # │  │  重参数化技巧：                                         │                        │
    # │  │  - 从标准正态采样噪声 ε                                 │                        │
    # │  │  - a = tanh(μ + σ × ε)                                  │                        │
    # │  │  - 这样梯度可以流过 mean 和 stddev                      │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 2: Critic 评估 Actor 采样动作的价值                                               │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  qs = critic(s, actions)  # 评估 Actor 的动作             │                        │
    # │  │  q = min(qs) 或 mean(qs)                                │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 3: 计算 Actor 损失（最大化软 Q 值）                                               │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  actor_loss = (α × log_probs - q).mean()                 │                        │
    # │  │                ───────────  ───                          │                        │
    # │  │                     │        │                         │                        │
    # │  │                   熵项      Q 值                         │                        │
    # │  │                                                          │                        │
    # │  │  解释：                                                   │                        │
    # │  │  - log_probs < 0，所以 α × log_probs 是负数              │                        │
    # │  │  - 最小化 loss = 最大化 -loss                            │                        │
    # │  │  - 最大化 (q - α × log_probs) = 最大化 Q - 熵惩罚        │                        │
    # │  │  - 既要高 Q 值，又要保持探索（高熵）                     │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 4: 自动调整温度系数 α（关键！）                                                   │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  alpha = log_param()  # 学习 log(α) 而不是 α            │                        │
    # │  │  entropy = -log_probs.mean()  # 当前策略的熵            │                        │
    # │  │  target_entropy = -0.5 × action_dim  # 目标熵            │                        │
    # │  │                                                          │                        │
    # │  │  alpha_loss = α × (entropy - target_entropy).mean()       │                        │
    # │  │                   ────────────────────────               │                        │
    # │  │                          │                               │                        │
    # │  │                  熵偏差（实际熵 - 目标熵）               │                        │
    # │  │                                                          │                        │
    # │  │  解释：                                                   │                        │
    # │  │  - 如果 entropy > target（太随机）：                    │                        │
    # │  │    alpha_loss > 0，α 减小 → 鼓励利用                  │                        │
    # │  │  - 如果 entropy < target（太保守）：                    │                        │
    # │  │    alpha_loss < 0，α 增大 → 鼓励探索                  │                        │
    # │  │  - 自动维持目标熵水平！                                 │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 5: 总 Actor 损失                                                                 │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  total_loss = actor_loss + alpha_loss                   │                        │
    # │  │                                                          │                        │
    # │  │  注意：alpha_loss 只更新 α，不影响 Actor 参数          │                        │
    # │  │  （通过 stop_gradient 实现）                           │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  反向传播更新 Actor 和 Alpha 参数                                                      │
    # └─────────────────────────────────────────────────────────────────────────────────────┘

    def actor_loss(self, batch, grad_params, rng):
        """Compute the SAC actor loss."""
        # Actor loss.
        dist = self.network.select('actor')(batch['observations'], params=grad_params)
        actions, log_probs = dist.sample_and_log_prob(seed=rng)

        qs = self.network.select('critic')(batch['observations'], actions=actions)
        if self.config['min_q']:
            q = jnp.min(qs, axis=0)
        else:
            q = jnp.mean(qs, axis=0)

        actor_loss = (log_probs * self.network.select('alpha')() - q).mean()

        # Entropy loss.
        alpha = self.network.select('alpha')(params=grad_params)
        entropy = -jax.lax.stop_gradient(log_probs).mean()
        alpha_loss = (alpha * (entropy - self.config['target_entropy'])).mean()

        total_loss = actor_loss + alpha_loss

        if self.config['tanh_squash']:
            action_std = dist._distribution.stddev()
        else:
            action_std = dist.stddev().mean()

        return total_loss, {
            'total_loss': total_loss,
            'actor_loss': actor_loss,
            'alpha_loss': alpha_loss,
            'alpha': alpha,
            'entropy': -log_probs.mean(),
            'std': action_std.mean(),
        }

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = critic_loss + actor_loss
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
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        action_dim = ex_actions.shape[-1]

        if config['target_entropy'] is None:
            config['target_entropy'] = -config['target_entropy_multiplier'] * action_dim

        # Define critic and actor networks.
        critic_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            ensemble=True,
        )

        actor_def = GCActor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            log_std_min=-5,
            tanh_squash=config['tanh_squash'],
            state_dependent_std=config['state_dependent_std'],
            const_std=False,
            final_fc_init_scale=config['actor_fc_scale'],
        )

        # Define the dual alpha variable.
        alpha_def = LogParam()

        network_info = dict(
            critic=(critic_def, (ex_observations, None, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, None, ex_actions)),
            actor=(actor_def, (ex_observations, None)),
            alpha=(alpha_def, ()),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_critic'] = params['modules_critic']

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='sac',  # Agent name.
            lr=1e-4,  # Learning rate.
            batch_size=256,  # Batch size.
            actor_hidden_dims=(256, 256),  # Actor network hidden dimensions.
            value_hidden_dims=(256, 256),  # Value network hidden dimensions.
            layer_norm=False,  # Whether to use layer normalization.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            target_entropy=ml_collections.config_dict.placeholder(float),  # Target entropy (None for automatic tuning).
            target_entropy_multiplier=0.5,  # Multiplier to dim(A) for target entropy.
            tanh_squash=True,  # Whether to squash actions with tanh.
            state_dependent_std=True,  # Whether to use state-dependent standard deviations for actor.
            actor_fc_scale=0.01,  # Final layer initialization scale for actor.
            min_q=True,  # Whether to use min Q (True) or mean Q (False).
        )
    )
    return config
# ┌─────────────────────────────────────────────────────────────────────────────────────────┐
# │                              训 练 阶 段                                                │
# ├─────────────────────────────────────────────────────────────────────────────────────────┤
# │                                                                                         │
# │  ┌─────────────────────────────────────────────────────────────────────────────────┐  │
# │  │                              CRITIC LOSS                                           │  │
# │  │                                                                                    │  │
# │  │   actor(s') ──► next_actions, next_log_probs                                       │  │
# │  │        │                                                                           │  │
# │  │        ▼                                                                           │  │
# │  │   target_critic(s', next_actions) ──► next_q                                       │  │
# │  │        │                                                                           │  │
# │  │        ▼                                                                           │  │
# │  │   target_q = r + γ × mask × (next_q - α × next_log_probs)  ← 软贝尔曼目标        │  │
# │  │        │                                                                           │  │
# │  │        ▼                                                                           │  │
# │  │   critic(s, a) ──► q                                                              │  │
# │  │        │                                                                           │  │
# │  │        ▼                                                                           │  │
# │  │   loss = (q - target_q)^2                                                          │  │
# │  │                                                                                    │  │
# │  └────────────────────────────────────────────────────────────────────────────────────┘  │
# │                                              │                                          │
# │                                              ▼                                          │
# │  ┌─────────────────────────────────────────────────────────────────────────────────┐  │
# │  │                              ACTOR LOSS                                          │  │
# │  │                                                                                    │  │
# │  │   actor(s) ──► actions, log_probs                                                  │  │
# │  │        │                                                                           │  │
# │  │        ▼                                                                           │  │
# │  │   critic(s, actions) ──► q                                                        │  │
# │  │        │                                                                           │  │
# │  │        ▼                                                                           │  │
# │  │   actor_loss = α × log_probs - q   ← 最大化 Q - 熵惩罚                             │  │
# │  │                                                                                    │  │
# │  │   alpha_loss = α × (entropy - target_entropy)   ← 自动调整温度                     │  │
# │  │                                                                                    │  │
# │  │   total_loss = actor_loss + alpha_loss                                             │  │
# │  │                                                                                    │  │
# │  └────────────────────────────────────────────────────────────────────────────────────┘  │
# │                                              │                                          │
# │                                              ▼                                          │
# │                                    联合优化（Adam）                                     │
# │                              critic_loss + actor_loss                                   │
# │                                                                                         │
# │                                              │                                          │
# │                                              ▼                                          │
# │                                    软更新 target_critic                                 │
# │                                                                                         │
# └─────────────────────────────────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────────────────────────────────┐
# │                              推 理 阶 段                                                │
# ├─────────────────────────────────────────────────────────────────────────────────────────┤
# │                                                                                         │
# │   actor(s) ──► 采样动作 ──► 执行 ──► 环境 ──► 新状态                                   │
# │                                                                                         │
# │   （保持随机性，temperature 控制探索程度）                                              │
# │                                                                                         │
# └─────────────────────────────────────────────────────────────────────────────────────────┘

# 推理流程
# ┌─────────────────────────────────────────────────────────────────────────────────────────┐
# │                              推理流程                                                    │
# └─────────────────────────────────────────────────────────────────────────────────────────┘
#
# 输入：当前观察 s
#
#      ┌────────────────────────────────────────────────────────────────────────────────┐
#      │                         步骤 1: Actor 采样动作                                │
#      │                                                                                │
#      │  ┌─────────────────┐                                                           │
#      │  │  actor(s)       │                                                           │
#      │  │       ↓         │                                                           │
#      │  │  dist = N(mean, │                                                           │
#      │  │        std)     │                                                           │
#      │  │       ↓         │                                                           │
#      │  │  action =       │                                                           │
#      │  │  dist.sample()  │  ◄── 从学习到的分布采样                                   │
#      │  │       ↓         │                                                           │
#      │  │  action =       │                                                           │
#      │  │  clip(action,   │                                                           │
#      │  │      -1, 1)     │                                                           │
#      │  └─────────────────┘                                                           │
#      │                                                                                │
#      │  注意：推理时仍然采样（不是取均值）！                                           │
#      │  这是 SAC 的特点：保持随机性，探索更鲁棒                                        │
#      │  （可以通过 temperature 调整随机程度）                                          │
#      └────────────────────────────────────────────────────────────────────────────────┘
#                                         │
#                                         ▼
#                                     执行动作
#                                         │
#                                         ▼
#                                     环境返回 s'
#                                         │
#                                         ▼
#                               循环直到结束