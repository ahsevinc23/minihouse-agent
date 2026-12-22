from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.example_libraries import optimizers

from action_generator import N_ACTIONS
from network import INPUT_CHANNELS, forward, init_network
from self_play import self_play

REPLAY_BUFFER_SIZE = 524_288
MIN_BUFFER_SIZE = 16_384
TRAIN_BATCH_SIZE = 4096
UPDATE_EVERY = 1024
LEARNING_RATE = 1e-3
L2_COEFF = 1e-4

opt_init, opt_update, get_params = optimizers.adam(LEARNING_RATE)


@partial(jax.jit, donate_argnums=(0,))
def _insert(buffer, positions, offset):
    """Write a block of positions into the device FIFO, reusing its storage."""
    indices = (offset + jnp.arange(positions[0].shape[0])) % buffer[0].shape[0]
    return tuple(x.at[indices].set(y, unique_indices=True) for x, y in zip(buffer, positions))


class ReplayBuffer:
    def __init__(self, capacity, min_size, batch_size, update_every, seed):
        if not 0 < batch_size <= min_size <= capacity or not 0 < update_every <= capacity:
            raise ValueError("Require 0 < batch_size <= min_size <= capacity and 0 < update_every <= capacity")
        self.data = (jnp.zeros((capacity, 6, 6, INPUT_CHANNELS), jnp.float32),
                     jnp.zeros((capacity, N_ACTIONS), jnp.float32),
                     jnp.zeros(capacity, jnp.float32))
        self.capacity = capacity
        self.min_size = min_size
        self.batch_size = batch_size
        self.update_every = update_every
        self.rng = np.random.default_rng(seed)
        self.total = 0
        self.pending = []
        self.needed = min_size % update_every or update_every

    def minibatches(self, games):
        """Consume finished games, carrying partially filled blocks across self-play rounds."""
        for game in games:
            start = 0
            while start < len(game[2]):
                stop = min(start + self.needed, len(game[2]))
                self.pending.append(tuple(x[start:stop] for x in game))
                self.needed -= stop - start
                start = stop
                if self.needed:
                    continue

                block = tuple(np.concatenate(parts) for parts in zip(*self.pending))
                self.data = _insert(self.data, block, self.total % self.capacity)
                self.total += len(block[2])
                self.pending.clear()
                self.needed = self.update_every
                if self.total >= self.min_size:
                    size = min(self.total, self.capacity)
                    indices = self.rng.choice(size, self.batch_size, replace=False)
                    yield tuple(x[indices] for x in self.data)


def loss_fn(params, batch_stats, batch):
    inputs, policies, outcomes = batch
    (logits, values), new_stats = forward(params, batch_stats, inputs, training=True)
    policy_loss = -jnp.mean(jnp.sum(policies * jax.nn.log_softmax(logits), axis=-1))
    value_loss = jnp.mean(jnp.square(values - outcomes))
    # Regularize convolution and dense kernels only.
    l2 = sum(jnp.sum(w * w) for w in jax.tree.leaves(params) if w.ndim > 1)
    loss = policy_loss + value_loss + L2_COEFF * l2
    return loss, (new_stats, policy_loss, value_loss)


@jax.jit
def train_step(step, opt_state, batch_stats, batch):
    params = get_params(opt_state)
    (loss, (new_stats, policy_loss, value_loss)), grads = jax.value_and_grad(
        loss_fn, has_aux=True)(params, batch_stats, batch)
    return opt_update(step, grads, opt_state), new_stats, jnp.stack((loss, policy_loss, value_loss))


def train(num_iterations, seed=0, *, replay_buffer_size=REPLAY_BUFFER_SIZE,
          min_buffer_size=MIN_BUFFER_SIZE, train_batch_size=TRAIN_BATCH_SIZE,
          update_every=UPDATE_EVERY, **self_play_kwargs):
    """Train from scratch and return (params, batch_stats) for network_fn."""
    key, init_key = jax.random.split(jax.random.key(seed))
    params, batch_stats = init_network(init_key)
    opt_state = opt_init(params)
    replay = ReplayBuffer(replay_buffer_size, min_buffer_size, train_batch_size, update_every, seed)
    step = 0

    for iteration in range(num_iterations):
        key, play_key = jax.random.split(key)
        # Self-play holds this snapshot while Adam updates the learner on completed games.
        games = self_play(get_params(opt_state), batch_stats, play_key, **self_play_kwargs)
        losses = []
        for batch in replay.minibatches(games):
            opt_state, batch_stats, metrics = train_step(step, opt_state, batch_stats, batch)
            step += 1
            losses.append(metrics)

        log = f"Iteration {iteration + 1} | updates {len(losses)}"
        if losses:
            loss, policy, value = np.mean(jax.device_get(losses), axis=0)
            log += f" | loss {loss:.4f} | policy {policy:.4f} | value {value:.4f}"
        print(log, flush=True)

    return get_params(opt_state), batch_stats
