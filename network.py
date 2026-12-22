import jax
import jax.numpy as jnp
import numpy as np

from board_state import BoardState, Piece
from game_state import MAX_MOVES

NUM_RES_BLOCKS = 6
HIDDEN_CHANNELS = 128
INPUT_CHANNELS = 22
POLICY_CHANNELS = 58
VALUE_CHANNELS = 8
VALUE_HIDDEN_DIM = 64


def encode(state: BoardState, repeated: jax.Array, move_count: jax.Array) -> jax.Array:
    """Encode a batch of positions from the side to move's perspective (B, 6, 6, 22)."""
    def pieces(x):
        return jnp.stack((
            x == Piece.K,
            (x == Piece.R) | (x == Piece.R_PROMOTED),
            (x == Piece.N) | (x == Piece.N_PROMOTED),
            (x == Piece.B) | (x == Piece.B_PROMOTED),
            x == Piece.P,
        ), axis=-1)

    board = state.Board
    kind = jnp.abs(board)
    promoted = (kind == Piece.R_PROMOTED) | (kind == Piece.N_PROMOTED) | (kind == Piece.B_PROMOTED)
    promotions = jnp.stack((promoted & (board > 0), promoted & (board < 0)), axis=-1)
    banks = jnp.concatenate((state.PlayerBank, state.OpponentBank), axis=-1) / 2
    counters = jnp.stack((repeated, move_count / MAX_MOVES), axis=-1)
    banks = jnp.broadcast_to(banks[..., None, None, :], board.shape + (8,))
    counters = jnp.broadcast_to(counters[..., None, None, :], board.shape + (2,))
    return jnp.concatenate((pieces(board), pieces(-board), banks, promotions, counters), axis=-1, dtype=jnp.float32)


def _policy_indices():
    """Map action_generator's action IDs to flattened (square, move plane) indices."""
    directions = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    moves = [(dr * n, dc * n) for dr, dc in directions for n in range(1, 6)]
    moves += [(-2, 1), (-1, 2), (1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1)]

    # Impossible from-to pairs use an out-of-bounds index for jnp.take's fill mode.
    normal = np.full((36, 36), 36 * POLICY_CHANNELS, np.int32)
    for src in range(36):
        row, col = divmod(src, 6)
        for plane, (dr, dc) in enumerate(moves):
            r, c = row + dr, col + dc
            if 0 <= r < 6 and 0 <= c < 6:
                normal[src, r * 6 + c] = src * POLICY_CHANNELS + plane

    # Rook promotions use normal moves. Extra promotions are ordered by file, direction, N/B.
    promotions = np.arange(6, 12)[:, None] * POLICY_CHANNELS + np.arange(48, 54)
    drops = np.arange(36)[None, :] * POLICY_CHANNELS + np.arange(54, 58)[:, None]
    return jnp.asarray(np.concatenate((normal.ravel(), promotions.ravel(), drops.ravel())), jnp.int32)


_POLICY_INDICES = _policy_indices()


def init_network(key: jax.Array):
    """Return (trainable parameters, BatchNorm running statistics) for network_fn."""
    keys = iter(jax.random.split(key, 2 * NUM_RES_BLOCKS + 5))
    he = jax.nn.initializers.he_normal()
    glorot = jax.nn.initializers.glorot_uniform()
    c = HIDDEN_CHANNELS

    def conv(size, inputs, outputs, scale=1.0):
        kernel = he(next(keys), (size, size, inputs, outputs))
        return kernel, jnp.full(outputs, scale), jnp.zeros(outputs)

    convs = [conv(3, INPUT_CHANNELS, c)]
    for _ in range(NUM_RES_BLOCKS):
        convs.append(conv(3, c, c))
        # Limit residual growth before self-play has any fitted BatchNorm statistics.
        convs.append(conv(3, c, c, scale=NUM_RES_BLOCKS ** -0.5))
    convs.append(conv(1, c, VALUE_CHANNELS))
    params = {
        "convs": tuple(convs),
        "policy": (glorot(next(keys), (c, POLICY_CHANNELS)), jnp.zeros(POLICY_CHANNELS)),
        "hidden": (he(next(keys), (36 * VALUE_CHANNELS, VALUE_HIDDEN_DIM)), jnp.zeros(VALUE_HIDDEN_DIM)),
        "value": (glorot(next(keys), (VALUE_HIDDEN_DIM, 1)), jnp.zeros(1)),
    }
    stats = tuple((jnp.zeros_like(bias), jnp.ones_like(bias)) for _, _, bias in convs)
    return params, stats


def forward(params, stats, x: jax.Array, *, training: bool):
    """Run encoded positions. Return ((policy logits, values), updated BatchNorm stats)."""
    updated = list(stats)

    def conv_bn(x, i):
        kernel, scale, bias = params["convs"][i]
        y = jax.lax.conv_general_dilated(x, kernel, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC"))
        mean, var = stats[i]
        if training:
            batch_mean = y.mean(axis=(0, 1, 2))
            batch_var = y.var(axis=(0, 1, 2))
            updated[i] = (0.9 * mean + 0.1 * batch_mean, 0.9 * var + 0.1 * batch_var)
            mean, var = batch_mean, batch_var
        return (y - mean) * jax.lax.rsqrt(var + 1e-5) * scale + bias

    x = jax.nn.relu(conv_bn(x, 0))
    for i in range(1, 2 * NUM_RES_BLOCKS + 1, 2):
        residual = jax.nn.relu(conv_bn(x, i))
        x = jax.nn.relu(x + conv_bn(residual, i + 1))

    # A shared linear projection at each square is a 1x1 convolution.
    w, b = params["policy"]
    policy = (x @ w + b).reshape(x.shape[0], -1)
    logits = jnp.take(policy, _POLICY_INDICES, axis=1, mode="fill", fill_value=0.0)

    v = jax.nn.relu(conv_bn(x, -1)).reshape(x.shape[0], -1)
    w, b = params["hidden"]
    v = jax.nn.relu(v @ w + b)
    w, b = params["value"]
    values = jnp.tanh(v @ w + b).squeeze(-1)
    return (logits, values), tuple(updated)


def network_fn(variables, state: BoardState, repeated: jax.Array, move_count: jax.Array):
    """Batched MCTS inference with frozen BatchNorm statistics."""
    outputs, _ = forward(*variables, encode(state, repeated, move_count), training=False)
    return outputs
