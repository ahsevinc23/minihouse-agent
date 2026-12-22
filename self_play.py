from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from action_generator import get_next_state
from game_state import GameState
from mcts import action_outcome, search
from network import encode, network_fn


@partial(jax.jit, static_argnames=("num_simulations", "max_depth"))
def _step(variables, key, games, restart, num_simulations, max_depth):
    policy = search(variables, key, games, network_fn, num_simulations, max_depth)
    repeated = jax.vmap(lambda g: g.times_seen(g.State.hash()) > 1)(games)
    inputs = encode(games.State, repeated, games.MovesCount)

    def play(game, action):
        state = get_next_state(game.State, action)
        done, reward, _ = action_outcome(game, state)
        next_game = jax.lax.cond(done & restart, GameState.init, lambda: game.play(state))
        return next_game, done, reward

    games, done, rewards = jax.vmap(play)(games, policy.action)
    return games, inputs, policy.action_weights, done, rewards


def _finish_game(history, reward):
    inputs, policies = zip(*history)
    # Reward is from the last mover's perspective. Every ply switches sides.
    values = np.full(len(history), reward, dtype=np.float32)
    values[-2::-2] *= -1
    return np.stack(inputs), np.stack(policies), values


def self_play(params, batch_stats, rng_key, batch_size=1024, self_play_steps=256,
              num_simulations=32, max_depth=32):
    """Yield each completed game's (inputs, MCTS policies, values) in move order.

    The NumPy arrays have shapes (T, 6, 6, 22), (T, N_ACTIONS), (T,).
    Each slot plays at least self_play_steps moves, then finishes its current game.
    The same network parameters and BatchNorm statistics are used throughout.
    """
    if min(batch_size, self_play_steps, num_simulations, max_depth) < 1:
        raise ValueError("Batch size, steps, simulations and depth must be positive")

    variables = params, batch_stats
    games = jax.tree.map(lambda x: jnp.broadcast_to(x, (batch_size,) + x.shape), GameState.init())
    histories = [[] for _ in range(batch_size)]
    step = 0
    while histories:
        step += 1
        restart = step < self_play_steps
        rng_key, key = jax.random.split(rng_key)
        games, inputs, policies, done, rewards = _step(
            variables, key, games, restart, num_simulations, max_depth)
        inputs, policies, done, rewards = jax.device_get((inputs, policies, done, rewards))

        for i, history in enumerate(histories):
            # Copy each row so a single long game cannot retain entire past batches.
            history.append((inputs[i].copy(), policies[i].copy()))
            if done[i]:
                samples = _finish_game(history, rewards[i])
                history.clear()
                yield samples

        # Refresh padding too if a duplicate game reaches a terminal state.
        if not restart and done.any():
            keep = np.flatnonzero(~done[:len(histories)])
            if keep.size == 0:
                return
            histories = [histories[i] for i in keep]
            # Only the search batch is padded. Duplicate rows never produce samples.
            size = min(batch_size, max(64, 1 << (len(keep) - 1).bit_length()))
            indices = np.pad(keep, (0, size - len(keep)), mode="edge")
            games = jax.tree.map(lambda x: x[indices], games)
