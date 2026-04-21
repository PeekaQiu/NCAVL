from typing import Any

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.encoders import GCEncoder, encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import MLP, GCActor, GCDiscreteActor, GCValue, Identity, LengthNormalize

# ┌─────────────────────────────────────────────────────────────────────────────────────────┐
# │                              推理流程（分层决策）                                         │
# └─────────────────────────────────────────────────────────────────────────────────────────┘
#
# 输入：当前观察 s_t，最终目标 goal
#
#      ┌────────────────────────────────────────────────────────────────────────────────┐
#      │                         步骤 1: 高层决策（High Actor）                           │
#      │                                                                                │
#      │  ┌─────────────────┐                                                           │
#      │  │  high_actor     │                                                           │
#      │  │  (s_t, goal)    │                                                           │
#      │  │       ↓         │                                                           │
#      │  │  dist = N(mean, │                                                           │
#      │  │        std)     │                                                           │
#      │  │       ↓         │                                                           │
#      │  │  goal_reps =    │                                                           │
#      │  │  dist.sample()  │  ◄── 采样子目标表示 φ(s_t, w)                             │
#      │  │       ↓         │                                                           │
#      │  │  归一化：       │                                                           │
#      │  │  goal_reps =    │                                                           │
#      │  │  goal_reps /    │                                                           │
#      │  │  ||goal_reps||  │                                                           │
#      │  │  × sqrt(dim)    │                                                           │
#      │  └─────────────────┘                                                           │
#      │                                                                                │
#      │  输出：子目标表示 goal_reps（10维向量）                                          │
#      │  含义："我应该朝着这个'方向/子目标'前进"                                       │
#      └────────────────────────────────────────────────────────────────────────────────┘
#                                         │
#                                         ▼ 传递给底层
#      ┌────────────────────────────────────────────────────────────────────────────────┐
#      │                        步骤 2: 底层决策（Low Actor）                            │
#      │                                                                                │
#      │  ┌─────────────────┐                                                           │
#      │  │  low_actor      │                                                           │
#      │  │  (s_t,          │                                                           │
#      │  │   goal_reps,    │  ◄── 子目标表示作为输入                                    │
#      │  │   goal_encoded  │                                                           │
#      │  │   =True)        │  ◄── 已经是编码好的表示                                    │
#      │  │       ↓         │                                                           │
#      │  │  dist = N(mean, │                                                           │
#      │  │        std)     │                                                           │
#      │  │       ↓         │                                                           │
#      │  │  action =       │                                                           │
#      │  │  dist.sample()  │  ◄── 采样动作                                              │
#      │  │       ↓         │                                                           │
#      │  │  action =       │                                                           │
#      │  │  clip(action,   │                                                           │
#      │  │      -1, 1)     │  ◄── 裁剪到 [-1, 1]                                        │
#      │  └─────────────────┘                                                           │
#      │                                                                                │
#      │  输出：动作 action（执行到环境中）                                               │
#      └────────────────────────────────────────────────────────────────────────────────┘
#                                         │
#                                         ▼
#                                     环境执行
#                                         │
#                                         ▼
#                                     返回 s_{t+1}
#                                         │
#                                         ▼
#                               循环（重新调用高层或复用子目标）
class HIQLAgent(flax.struct.PyTreeNode):
    """Hierarchical implicit Q-learning (HIQL) agent."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def expectile_loss(adv, diff, expectile):
        """Compute the expectile loss."""
        # ┌─────────────────────────────────────────────────────────────────────────────────────┐
        # │                           VALUE LOSS 计算流程                                        │
        # ├─────────────────────────────────────────────────────────────────────────────────────┤
        # │                                                                                     │
        # │  和 GCIVL 相同，使用：                                                               │
        # │  - 双 Value 网络集成（ensemble=True）                                                │
        # │  - 目标网络计算优势（用于加权）                                                       │
        # │  - 当前网络计算损失（用于梯度）                                                       │
        # │  - 贝尔曼方程：q = r + γ × min(next_v1_t, next_v2_t)                                │
        # │                                                                                     │
        # │  唯一区别：Value 输入使用 goal_rep 编码器                                           │
        # │  V(s, g) = V(s, φ([s; g]))                                                         │
        # │          └── Goal Rep 网络编码                                                       │
        # └─────────────────────────────────────────────────────────────────────────────────────┘
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**2)

    def value_loss(self, batch, grad_params):
        """Compute the IVL value loss.

        This value loss is similar to the original IQL value loss, but involves additional tricks to stabilize training.
        For example, when computing the expectile loss, we separate the advantage part (which is used to compute the
        weight) and the difference part (which is used to compute the loss), where we use the target value function to
        compute the former and the current value function to compute the latter. This is similar to how double DQN
        mitigates overestimation bias.
        """
        (next_v1_t, next_v2_t) = self.network.select('target_value')(batch['next_observations'], batch['value_goals'])
        next_v_t = jnp.minimum(next_v1_t, next_v2_t)
        q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v_t

        (v1_t, v2_t) = self.network.select('target_value')(batch['observations'], batch['value_goals'])
        v_t = (v1_t + v2_t) / 2
        adv = q - v_t

        q1 = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v1_t
        q2 = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v2_t
        (v1, v2) = self.network.select('value')(batch['observations'], batch['value_goals'], params=grad_params)
        v = (v1 + v2) / 2

        value_loss1 = self.expectile_loss(adv, q1 - v1, self.config['expectile']).mean()
        value_loss2 = self.expectile_loss(adv, q2 - v2, self.config['expectile']).mean()
        value_loss = value_loss1 + value_loss2

        return value_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
        }
# ┌─────────────────────────────────────────────────────────────────────────────────────┐
    # │                       LOW-LEVEL ACTOR LOSS 计算流程                                  │
    # ├─────────────────────────────────────────────────────────────────────────────────────┤
    # │                                                                                     │
    # │  步骤 1: 计算时序差分优势（和 GCIVL 相同）                                           │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  v = V(s_t, low_goal)   nv = V(s_{t+1}, low_goal)       │                        │
    # │  │  adv = nv - v   （执行动作后状态价值的变化）            │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 2: 计算 AWR 权重                                                               │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  exp_a = exp(adv × low_alpha)  # low_alpha = 3.0        │                        │
    # │  │  exp_a = min(exp_a, 100.0)                              │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 3: 计算子目标表示（关键！）                                                     │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  goal_reps = goal_rep([s_t; low_goal])   # φ([s; g])    │                        │
    # │  │                                                          │                        │
    # │  │  可选：stop_gradient(goal_reps)                          │                        │
    # │  │  （默认 True，不让底层策略影响子目标编码）               │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 4: Low Actor 输出动作分布                                                       │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  dist = low_actor(s_t, goal_reps, goal_encoded=True)      │                        │
    # │  │                                                          │                        │
    # │  │  注意：goal_encoded=True 表示输入已经是 φ，不用再编码    │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 5: AWR 加权模仿学习                                                             │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  log_prob = dist.log_prob(a_t)  # 专家动作的对数概率     │                        │
    # │  │  low_actor_loss = -(exp_a × log_prob).mean()             │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # └─────────────────────────────────────────────────────────────────────────────────────┘
    def low_actor_loss(self, batch, grad_params):
        """Compute the low-level actor loss."""
        v1, v2 = self.network.select('value')(batch['observations'], batch['low_actor_goals'])
        nv1, nv2 = self.network.select('value')(batch['next_observations'], batch['low_actor_goals'])
        v = (v1 + v2) / 2
        nv = (nv1 + nv2) / 2
        adv = nv - v

        exp_a = jnp.exp(adv * self.config['low_alpha'])
        exp_a = jnp.minimum(exp_a, 100.0)

        # Compute the goal representations of the subgoals.
        goal_reps = self.network.select('goal_rep')(
            jnp.concatenate([batch['observations'], batch['low_actor_goals']], axis=-1),
            params=grad_params,
        )
        if not self.config['low_actor_rep_grad']:
            # Stop gradients through the goal representations.
            goal_reps = jax.lax.stop_gradient(goal_reps)
        dist = self.network.select('low_actor')(batch['observations'], goal_reps, goal_encoded=True, params=grad_params)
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
# ┌─────────────────────────────────────────────────────────────────────────────────────┐
    # │                      HIGH-LEVEL ACTOR LOSS 计算流程                                  │
    # ├─────────────────────────────────────────────────────────────────────────────────────┤
    # │                                                                                     │
    # │  步骤 1: 计算子目标完成优势（关键区别！）                                             │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  v = V(s_t, high_goal)                                  │                        │
    # │  │  nv = V(high_target, high_goal)  # 不是 next_obs！      │                        │
    # │  │          └─────────────────────┐                        │                        │
    # │  │                               ▼                        │                        │
    # │  │  high_target 是子目标（中间状态），不是下一步！           │                        │
    # │  │                                                          │                        │
    # │  │  adv = nv - v   （到达子目标后的价值变化）                │                        │
    # │  │                                                          │                        │
    # │  │  解释：评估"选择这个子目标作为中间点"有多好              │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 2: 计算 AWR 权重                                                               │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  exp_a = exp(adv × high_alpha)  # high_alpha = 3.0      │                        │
    # │  │  exp_a = min(exp_a, 100.0)                              │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 3: High Actor 输出子目标表示分布                                                │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  dist = high_actor(s_t, high_goal)                       │                        │
    # │  │                                                          │                        │
    # │  │  注意：输出维度是 rep_dim=10（子目标表示维度）           │                        │
    # │  │  不是动作维度！                                         │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 4: 计算目标子目标表示（作为监督信号）                                           │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  target = goal_rep([s_t; high_actor_targets])            │                        │
    # │  │              └────────────────┐                         │                        │
    # │  │                               ▼                         │                        │
    # │  │  high_actor_targets 是从轨迹中采样的子目标（中间状态）   │                        │
    # │  │  作为"专家示范"告诉高层策略"应该选哪个子目标"          │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # │                              ▼                                                      │
    # │  步骤 5: AWR 加权模仿                                                                   │
    # │  ┌─────────────────────────────────────────────────────────┐                        │
    # │  │  log_prob = dist.log_prob(target)  # 目标子目标的概率   │                        │
    # │  │  high_actor_loss = -(exp_a × log_prob).mean()            │                        │
    # │  │                                                          │                        │
    # │  │  含义：如果到达这个子目标后价值提升大（adv高）          │                        │
    # │  │  就好好学习这个子目标选择                              │                        │
    # │  └─────────────────────────────────────────────────────────┘                        │
    # └─────────────────────────────────────────────────────────────────────────────────────┘
    def high_actor_loss(self, batch, grad_params):
        """Compute the high-level actor loss."""
        v1, v2 = self.network.select('value')(batch['observations'], batch['high_actor_goals'])
        nv1, nv2 = self.network.select('value')(batch['high_actor_targets'], batch['high_actor_goals'])
        v = (v1 + v2) / 2
        nv = (nv1 + nv2) / 2
        adv = nv - v

        exp_a = jnp.exp(adv * self.config['high_alpha'])
        exp_a = jnp.minimum(exp_a, 100.0)

        dist = self.network.select('high_actor')(batch['observations'], batch['high_actor_goals'], params=grad_params)
        target = self.network.select('goal_rep')(
            jnp.concatenate([batch['observations'], batch['high_actor_targets']], axis=-1)
        )
        log_prob = dist.log_prob(target)

        actor_loss = -(exp_a * log_prob).mean()

        return actor_loss, {
            'actor_loss': actor_loss,
            'adv': adv.mean(),
            'bc_log_prob': log_prob.mean(),
            'mse': jnp.mean((dist.mode() - target) ** 2),
            'std': jnp.mean(dist.scale_diag),
        }

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}

        value_loss, value_info = self.value_loss(batch, grad_params)
        for k, v in value_info.items():
            info[f'value/{k}'] = v

        low_actor_loss, low_actor_info = self.low_actor_loss(batch, grad_params)
        for k, v in low_actor_info.items():
            info[f'low_actor/{k}'] = v

        high_actor_loss, high_actor_info = self.high_actor_loss(batch, grad_params)
        for k, v in high_actor_info.items():
            info[f'high_actor/{k}'] = v

        loss = value_loss + low_actor_loss + high_actor_loss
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
        self.target_update(new_network, 'value')

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the actor.

        It first queries the high-level actor to obtain subgoal representations, and then queries the low-level actor
        to obtain raw actions.
        """
        high_seed, low_seed = jax.random.split(seed)

        high_dist = self.network.select('high_actor')(observations, goals, temperature=temperature)
        goal_reps = high_dist.sample(seed=high_seed)
        goal_reps = goal_reps / jnp.linalg.norm(goal_reps, axis=-1, keepdims=True) * jnp.sqrt(goal_reps.shape[-1])

        low_dist = self.network.select('low_actor')(observations, goal_reps, goal_encoded=True, temperature=temperature)
        actions = low_dist.sample(seed=low_seed)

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

        # Define (state-dependent) subgoal representation phi([s; g]) that outputs a length-normalized vector.
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            goal_rep_seq = [encoder_module()]
        else:
            goal_rep_seq = []
        goal_rep_seq.append(
            MLP(
                hidden_dims=(*config['value_hidden_dims'], config['rep_dim']),
                activate_final=False,
                layer_norm=config['layer_norm'],
            )
        )
        goal_rep_seq.append(LengthNormalize())
        goal_rep_def = nn.Sequential(goal_rep_seq)

        # Define the encoders that handle the inputs to the value and actor networks.
        # The subgoal representation phi([s; g]) is trained by the parameterized value function V(s, phi([s; g])).
        # The high-level actor predicts the subgoal representation phi([s; w]) for subgoal w given s and g.
        # The low-level actor predicts actions given the current state s and the subgoal representation phi([s; w]).
        if config['encoder'] is not None:
            # Pixel-based environments require visual encoders for state inputs, in addition to the pre-defined shared
            # encoder for subgoal representations.

            # Value: V(encoder^V(s), phi([s; g]))
            value_encoder_def = GCEncoder(state_encoder=encoder_module(), concat_encoder=goal_rep_def)
            target_value_encoder_def = GCEncoder(state_encoder=encoder_module(), concat_encoder=goal_rep_def)
            # Low-level actor: pi^l(. | encoder^l(s), phi([s; w]))
            low_actor_encoder_def = GCEncoder(state_encoder=encoder_module(), concat_encoder=goal_rep_def)
            # High-level actor: pi^h(. | encoder^h([s; g]))
            high_actor_encoder_def = GCEncoder(concat_encoder=encoder_module())
        else:
            # State-based environments only use the pre-defined shared encoder for subgoal representations.

            # Value: V(s, phi([s; g]))
            value_encoder_def = GCEncoder(state_encoder=Identity(), concat_encoder=goal_rep_def)
            target_value_encoder_def = GCEncoder(state_encoder=Identity(), concat_encoder=goal_rep_def)
            # Low-level actor: pi^l(. | s, phi([s; w]))
            low_actor_encoder_def = GCEncoder(state_encoder=Identity(), concat_encoder=goal_rep_def)
            # High-level actor: pi^h(. | s, g) (i.e., no encoder)
            high_actor_encoder_def = None

        # Define value and actor networks.
        value_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            ensemble=True,
            gc_encoder=value_encoder_def,
        )
        target_value_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            ensemble=True,
            gc_encoder=target_value_encoder_def,
        )

        if config['discrete']:
            low_actor_def = GCDiscreteActor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                gc_encoder=low_actor_encoder_def,
            )
        else:
            low_actor_def = GCActor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                state_dependent_std=False,
                const_std=config['const_std'],
                gc_encoder=low_actor_encoder_def,
            )

        high_actor_def = GCActor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=config['rep_dim'],
            state_dependent_std=False,
            const_std=config['const_std'],
            gc_encoder=high_actor_encoder_def,
        )

        network_info = dict(
            goal_rep=(goal_rep_def, (jnp.concatenate([ex_observations, ex_goals], axis=-1))),
            value=(value_def, (ex_observations, ex_goals)),
            target_value=(target_value_def, (ex_observations, ex_goals)),
            low_actor=(low_actor_def, (ex_observations, ex_goals)),
            high_actor=(high_actor_def, (ex_observations, ex_goals)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_value'] = params['modules_value']

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters.
            agent_name='hiql',  # Agent name.
            lr=3e-4,  # Learning rate.
            batch_size=1024,  # Batch size.
            actor_hidden_dims=(512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            expectile=0.7,  # IQL expectile.
            low_alpha=3.0,  # Low-level AWR temperature.
            high_alpha=3.0,  # High-level AWR temperature.
            subgoal_steps=25,  # Subgoal steps.
            rep_dim=10,  # Goal representation dimension.
            low_actor_rep_grad=False,  # Whether low-actor gradients flow to goal representation (use True for pixels).
            const_std=True,  # Whether to use constant standard deviation for the actors.
            discrete=False,  # Whether the action space is discrete.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
            # Dataset hyperparameters.
            dataset_class='HGCDataset',  # Dataset class name.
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

# ┌─────────────────────────────────────────────────────────────────────────────────────────┐
# │                              HIQL 完整架构                                                │
# └─────────────────────────────────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────────────────────────────────┐
# │                                    训 练 阶 段                                          │
# ├─────────────────────────────────────────────────────────────────────────────────────────┤
# │                                                                                         │
# │  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────┐  │
# │  │   Goal Rep      │    │     Value       │    │   Low Actor     │    │  High Actor │  │
# │  │   φ([s; g])     │◄───┤  V(s, φ([s; g]))│◄───┤  π^l(a|s,φ)     │    │  π^h(φ|s,g) │  │
# │  │                 │    │                 │    │                 │    │             │  │
# │  │  MLP +          │    │  双网络集成     │    │  输入：s, φ     │    │  输入：s,g  │  │
# │  │  LengthNorm     │    │  目标网络软更新 │    │  输出：动作     │    │  输出：φ    │  │
# │  │                 │    │  expectile loss │    │  AWR加权模仿    │    │  AWR加权模仿│  │
# │  └────────┬────────┘    └────────┬────────┘    └────────┬────────┘    └──────┬──────┘  │
# │           │                      │                      │                     │        │
# │           │                      │                      │                     │        │
# │           └──────────────────────┴──────────────────────┴─────────────────────┘        │
# │                                      │                                                  │
# │                                      ▼                                                  │
# │                              联合优化（Adam）                                           │
# │                           value_loss + low_loss + high_loss                             │
# │                                                                                         │
# └─────────────────────────────────────────────────────────────────────────────────────────┘
#
# ┌─────────────────────────────────────────────────────────────────────────────────────────┐
# │                                    推 理 阶 段                                          │
# ├─────────────────────────────────────────────────────────────────────────────────────────┤
# │                                                                                         │
# │   观察 s，目标 g                                                                        │
# │        │                                                                                │
# │        ▼                                                                                │
# │   ┌──────────────┐                                                                      │
# │   │ High Actor   │  π^h(· | s, g)                                                       │
# │   │              │  ──► 输出子目标表示分布                                              │
# │   │              │  ──► 采样 φ ~ N(mean, std)                                           │
# │   │              │  ──► 归一化 φ = φ / ||φ|| × √dim                                    │
# │   └──────┬───────┘                                                                      │
# │          │ φ（子目标表示）                                                               │
# │          ▼                                                                              │
# │   ┌──────────────┐                                                                      │
# │   │  Low Actor   │  π^l(· | s, φ)                                                      │
# │   │              │  ──► 输入已经是编码好的 φ                                            │
# │   │              │  ──► 输出动作分布                                                    │
# │   │              │  ──► 采样动作 a                                                      │
# │   └──────┬───────┘                                                                      │
# │          │ a                                                                            │
# │          ▼                                                                              │
# │      执行动作                                                                           │
# │                                                                                         │
# │   每隔 subgoal_steps 步，重新调用 High Actor 生成新子目标                               │
# │   （或者每个时间步都调用，取决于实现）                                                  │
# │                                                                                         │
# └─────────────────────────────────────────────────────────────────────────────────────────┘