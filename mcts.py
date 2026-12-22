from functools import partial
from typing import Callable, NamedTuple
import jax
import jax.numpy as jnp
import mctx
from board_state import BoardState
from game_state import GameState, MAX_MOVES
from action_generator import get_legal_actions, get_next_state, has_check

# (variables, batched boards, repeated, move count) -> (logits (B, N_ACTIONS), values (B,))
NetworkFn = Callable[[object, BoardState, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]
_ILLEGAL_LOGIT = -1e9
_NO_PATH = jnp.zeros((1, 2), jnp.uint32)


class Node(NamedTuple):
    State: BoardState
    MovesSeen: jax.Array  #this one is bounded by max depth so it takes less space than the one in GameState
    depth: jax.Array


def _evaluate_position(game: GameState, state: BoardState, moves_seen: jax.Array, depth: jax.Array):
    legal_actions = get_legal_actions(state)
    no_actions = ~legal_actions.any()
    hash = state.hash()
    times_seen_on_path = jnp.all(moves_seen == hash, -1) & (jnp.arange(len(moves_seen)) < depth - 1)
    previous_visits = game.times_seen(hash) + times_seen_on_path.sum()
    is_terminal = no_actions | (previous_visits >= 2) | (game.MovesCount + depth >= MAX_MOVES)
    reward = (no_actions & has_check(state.Board)).astype(jnp.float32) #1 if win, 0 othw (loser's -1 comes from the sign flip)
    return (is_terminal, reward, legal_actions), hash, previous_visits > 0


def action_outcome(game: GameState, state: BoardState, moves_seen: jax.Array = _NO_PATH, depth: jax.Array = 1):
    '''for a position `depth` actions after `game`: (is_terminal, reward for the last player, legal actions)'''
    outcome, _, _ = _evaluate_position(game, state, moves_seen, depth)
    return outcome


def _expand(game: GameState, node: Node, action: jax.Array, gamma: float):
    state = get_next_state(node.State, action)
    depth = node.depth + 1
    (is_terminal, reward, legal_actions), state_hash, repeated = _evaluate_position(game, state, node.MovesSeen, depth)
    child = Node(state, node.MovesSeen.at[node.depth].set(state_hash), depth)
    discount = jnp.where(is_terminal, 0.0, -gamma) #discount is 0 for terminal states and -gamma for normal
    return child, reward, discount, legal_actions, repeated


def _make_recurrent_fn(games: GameState, network_fn: NetworkFn, gamma: float):
    '''needed for mctx'''
    def recurrent_fn(params, _, actions, nodes):
        children, rewards, discounts, legal_actions, repeated = jax.vmap(_expand, (0, 0, 0, None))(games, nodes, actions, gamma)
        logits, values = network_fn(params, children.State, repeated, games.MovesCount + children.depth)
        return mctx.RecurrentFnOutput(
            reward=rewards,
            discount=discounts,
            prior_logits=jnp.where(legal_actions, logits, _ILLEGAL_LOGIT),
            value=values,
        ), children
    return recurrent_fn


def _make_root(params, game: GameState, network_fn: NetworkFn, legal_actions: jax.Array, max_depth: int):
    # The game history already includes the root, unlike a newly expanded child.
    repeated = jax.vmap(lambda g: g.times_seen(g.State.hash()) > 1)(game)
    logits, values = network_fn(params, game.State, repeated, game.MovesCount)
    batch_size = values.shape[0]
    nodes = Node(game.State, jnp.zeros((batch_size, max_depth, 2), jnp.uint32), jnp.zeros(batch_size, jnp.int32))
    return mctx.RootFnOutput(prior_logits=jnp.where(legal_actions, logits, _ILLEGAL_LOGIT), value=values, embedding=nodes)


@partial(jax.jit, static_argnames=("network_fn", "num_simulations", "max_depth"))
def search(params, _, game: GameState, network_fn: NetworkFn,
           num_simulations: int, max_depth: int, gamma: float = 1.0) -> mctx.PolicyOutput:
    '''
    Each call to search does this for every game in the batch at once:

    - Finds legal actions from the root (game) and run the network to give them (logits l(a), value v).
    - Sample Gumbel noise; keep the top 16 actions with highest l(a) + noise
    - Repeat num_simulations times:
        - Pick the least-visited remaining candidate
        - follow the action argmax_a [ π'(a) - N(a) / (1 + ΣN) ]

                where π' = softmax(l(a) + σ(Q(a))), Q(a) = v_mix if a is unvisited,
                        σ(q) = (50 + max visits) · 0.1 · q  (q rescaled to 0..1 in the node);
                repeat until reaching an unvisited state-action pair.
        - Play that action, get (logits l(a), value v) and R (1 = checkmate, else 0) for the resulting state.
        - start with G = v, update visit counts and add G = R - γG (R if terminal) to the Q values up the path, flipping sign at each step
        - Periodically drop half of the candidates with lowest l(a) + noise + σ(Q(a))
    - Return the last surviving candidate as the action to play, and softmax(action scores + scaled q values)
      as the training target π.
    - Discard the tree.
    '''
    legal_actions = jax.vmap(get_legal_actions)(game.State)
    root = _make_root(params, game, network_fn, legal_actions, max_depth)
    return mctx.gumbel_muzero_policy(
        params, _, root, _make_recurrent_fn(game, network_fn, gamma),
        num_simulations=num_simulations, max_depth=max_depth, invalid_actions=~legal_actions)
