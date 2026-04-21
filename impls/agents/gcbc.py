from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.encoders import GCEncoder, encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCActor, GCDiscreteActor


class GCBCAgent(flax.struct.PyTreeNode):
    """Goal-conditioned behavioral cloning (GCBC) agent."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def actor_loss(self, batch, grad_params, rng=None):
        """Compute the BC actor loss."""
        dist = self.network.select('actor')(batch['observations'], batch['actor_goals'], params=grad_params)
        # self.network.select('actor') → 从网络中选出名叫"actor"的策略网络
        # batch['observations'] → 当前状态（比如：机器人在哪、看到了什么）
        # batch['actor_goals'] → 目标状态（比如：要把东西放哪）
        # params=grad_params → 当前的网络参数（我们要优化的）
        # 合起来：Actor 网络接收"当前状态+目标"，输出一个动作分布
        log_prob = dist.log_prob(batch['actions'])
        # 计算专家动作在当前分布下的对数概率： dist 是 Actor 预测的分布（比如：高斯分布，均值是"我认为最好的动作"）
        # batch['actions'] 是专家实际做的动作
        # log_prob 越大 → 专家动作越符合我们预测的分布
        actor_loss = -log_prob.mean()
        # 损失函数 = 负的平均对数概率
        # 为什么加负号？因为我们用梯度下降最小化损失，而我们要最大化专家动作的概率
        # 最小化 -log_prob = 最大化 log_prob
        actor_info = {
            'actor_loss': actor_loss,
            'bc_log_prob': log_prob.mean(),
        }
        # 如果是连续动作空间，额外记录：
        # mse：预测动作的均值与专家动作的均方误差（越小越好）
        # std：分布的标准差（反映网络的不确定性）
        if not self.config['discrete']:
            actor_info.update(
                {
                    'mse': jnp.mean((dist.mode() - batch['actions']) ** 2),
                    'std': jnp.mean(dist.scale_diag),
                }
            )

        return actor_loss, actor_info

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng = jax.random.split(rng)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v
        # GCBC 只有 Actor 损失，所以总损失 = Actor 损失
        loss = actor_loss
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
        temperature=1.0,    # 采样温度（控制随机性）temperature=1.0：按正常分布采样; temperature→0：接近 deterministic（总是选均值）; temperature>1：更随机（探索更多）
    ):
        """Sample actions from the actor."""
        dist = self.network.select('actor')(observations, goals, temperature=temperature)
        actions = dist.sample(seed=seed) # 从分布中采样一个具体动作, 如果是连续动作，裁剪到 [-1, 1] 范围（标准化常见做法）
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
            ex_observations: Example batch of observations. 示例观察（用来推断输入维度）
            ex_actions: Example batch of actions. In discrete-action MDPs, this should contain the maximum action value. 示例动作（用来推断动作维度）
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_goals = ex_observations
        if config['discrete']:
            action_dim = ex_actions.max() + 1  # 离散动作：类别数
        else:
            action_dim = ex_actions.shape[-1]  # 连续动作：动作维度

        # Define encoder.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['actor'] = GCEncoder(concat_encoder=encoder_module())

        # Define actor network. 如果处理图像输入，创建编码器（CNN）把图像压缩成向量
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
                state_dependent_std=False, # 标准差不依赖状态
                const_std=config['const_std'],  # 是否用固定标准差
                gc_encoder=encoders.get('actor'),
            )
        # 根据动作类型创建对应的 Actor 网络
        network_info = dict(
            actor=(actor_def, (ex_observations, ex_goals)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}
        # 打包网络定义和示例输入（初始化时用)
        network_def = ModuleDict(networks) # 把多个模块打包成字典
        network_tx = optax.adam(learning_rate=config['lr']) # 创建 Adam 优化器
        network_params = network_def.init(init_rng, **network_args)['params'] # 初始化网络参数（随机初始化权重）
        network = TrainState.create(network_def, network_params, tx=network_tx) # 创建可训练状态（包含参数+优化器状态）

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters.
            agent_name='gcbc',  # Agent name.
            lr=3e-4,  # Learning rate.
            batch_size=1024,  # Batch size.
            actor_hidden_dims=(512, 512, 512),  # Actor network hidden dimensions.
            discount=0.99,  # Discount factor (unused by default; can be used for geometric goal sampling in GCDataset).
            const_std=True,  # Whether to use constant standard deviation for the actor.
            discrete=False,  # Whether the action space is discrete.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
            # Dataset hyperparameters.
            dataset_class='GCDataset',  # Dataset class name.
            value_p_curgoal=0.0,  # Unused (defined for compatibility with GCDataset).
            value_p_trajgoal=1.0,  # Unused (defined for compatibility with GCDataset).
            value_p_randomgoal=0.0,  # Unused (defined for compatibility with GCDataset).
            value_geom_sample=False,  # Unused (defined for compatibility with GCDataset).
            actor_p_curgoal=0.0,  # Probability of using the current state as the actor goal.
            actor_p_trajgoal=1.0,  # Probability of using a future state in the same trajectory as the actor goal.
            actor_p_randomgoal=0.0,  # Probability of using a random state as the actor goal.
            actor_geom_sample=False,  # Whether to use geometric sampling for future actor goals.
            gc_negative=True,  # Unused (defined for compatibility with GCDataset).
            p_aug=0.0,  # Probability of applying image augmentation.
            frame_stack=ml_collections.config_dict.placeholder(int),  # Number of frames to stack.
        )
    )
    return config

# GCBC 的完整流程图

# 训练阶段：
# ┌─────────────────────────────────────────────────────────┐
# │  1. 从专家数据采样一批 (obs, action, goal)               │
# │     - goal 通常是轨迹中未来的某个状态                    │
# │  2. Actor 网络输入 (obs, goal) → 输出动作分布 dist       │
# │  3. 计算专家 action 在 dist 中的概率                     │
# │  4. 损失 = -log(概率)，最小化损失（梯度下降）            │
# │  5. 重复步骤 1-4，直到收敛                               │
# └─────────────────────────────────────────────────────────┘
#
# 推理阶段：
# ┌─────────────────────────────────────────────────────────┐
# │  1. 给定当前 obs 和目标 goal                             │
# │  2. Actor 输出动作分布                                   │
# │  3. 从分布采样一个动作                                   │
# │  4. 执行动作，观察新状态                                 │
# │  5. 如果到达 goal，结束；否则重复 1-4                    │
# └─────────────────────────────────────────────────────────┘