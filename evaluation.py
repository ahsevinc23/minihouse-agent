"""Compare a Minihouse checkpoint with its untrained initialization."""

import jax
import jax.numpy as jnp
import numpy as np

from game_state import GameState, MAX_MOVES
from network import init_network
from self_play import _step


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as data:
        _, init_key = jax.random.split(jax.random.key(int(data["seed"])))
        initial = init_network(init_key)
        tree = jax.tree.structure(initial)
        trained = tree.unflatten([jnp.asarray(data[f"arr_{i}"]) for i in range(tree.num_leaves)])
        return trained, initial, int(data["step"])


def _play(first, second, count, seed, num_simulations, max_depth):
    """Return each game's result from the first player's perspective."""
    games = jax.tree.map(lambda x: jnp.broadcast_to(x, (count,) + x.shape), GameState.init())
    finished = np.zeros(count, dtype=bool)
    scores = np.zeros(count, dtype=np.int8)
    key = jax.random.key(seed)
    for ply in range(MAX_MOVES):
        key, move_key = jax.random.split(key)
        variables = first if ply % 2 == 0 else second
        # Restart finished slots to keep the batch valid. Only their first result counts.
        games, _, _, done, rewards = _step(variables, move_key, games, True, num_simulations, max_depth)
        done, rewards = jax.device_get((done, rewards))
        ended = done & ~finished
        scores[ended] = rewards[ended] * (1 if ply % 2 == 0 else -1)
        finished |= done
        if finished.all():
            return scores
    raise RuntimeError("Some games did not terminate at the move limit")


def _report(label, scores):
    wins = int((scores > 0).sum())
    draws = int((scores == 0).sum())
    losses = len(scores) - wins - draws
    print(f"{label:10} | {wins} wins · {draws} draws · {losses} losses | "
          f"win rate {wins / len(scores):.1%} · score {(wins + 0.5 * draws) / len(scores):.1%}", flush=True)
    return wins, draws, losses


def evaluate(checkpoint, num_games=100, seed=0, num_simulations=32, max_depth=32):
    """Play paired games and return (wins, draws, losses) for the trained network."""
    if num_games < 2 or num_games % 2:
        raise ValueError("num_games must be a positive even number")
    trained, initial, step = load_checkpoint(checkpoint)
    print(f"Step {step:,} vs step 0 · {num_games} games · {num_simulations} simulations per move", flush=True)
    # Replay the same Gumbel noise with the players swapped in each pair.
    first = _play(trained, initial, num_games // 2, seed, num_simulations, max_depth)
    _report("As first", first)
    second = -_play(initial, trained, num_games // 2, seed, num_simulations, max_depth)
    _report("As second", second)
    return _report("Total", np.concatenate((first, second)))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--games", type=int, default=100)
    args = parser.parse_args()
    evaluate(args.checkpoint, num_games=args.games)
