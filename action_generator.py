import numpy as np
import jax
import jax.numpy as jnp
from board_state import BoardState, Piece, Bank

# the following precomputed expressions are used as masks to speed up legal action checks

_SQUARES = np.arange(36)

_CAPTURED_PIECE_TO_BANK_INDEX = np.array([0, 0, Bank.R, Bank.P, Bank.N, Bank.P, Bank.B, Bank.P, Bank.P])
_BANK_INDEX_TO_PIECE = np.array([Piece.R, Piece.N, Piece.B, Piece.P], np.int8)

# 2d arrays for distances between square pairs
_HORIZONTAL_DISTANCES = _SQUARES[None] // 6 - _SQUARES[:, None] // 6
_VERTICAL_DISTANCES = _SQUARES[None] % 6 - _SQUARES[:, None] % 6

# legal move arrays per figure
_KING = np.maximum(abs(_HORIZONTAL_DISTANCES), abs(_VERTICAL_DISTANCES)) == 1
_KNIGHT = abs(_HORIZONTAL_DISTANCES * _VERTICAL_DISTANCES) == 2
_ROOK = (_HORIZONTAL_DISTANCES == 0) ^ (_VERTICAL_DISTANCES == 0)
_BISHOP = (abs(_HORIZONTAL_DISTANCES) == abs(_VERTICAL_DISTANCES)) & (_HORIZONTAL_DISTANCES != 0)
_PAWN_PUSH = (_HORIZONTAL_DISTANCES == -1) & (_VERTICAL_DISTANCES == 0)
_PAWN_CAPTURE = (_HORIZONTAL_DISTANCES == -1) & (abs(_VERTICAL_DISTANCES) == 1)

# legal from-to pairs per figure
_ATTACKS = np.zeros((9, 36, 36), bool)
_ATTACKS[Piece.K] = _KING
_ATTACKS[[Piece.R, Piece.R_PROMOTED]] = _ROOK
_ATTACKS[[Piece.N, Piece.N_PROMOTED]] = _KNIGHT
_ATTACKS[[Piece.B, Piece.B_PROMOTED]] = _BISHOP
_ATTACKS[Piece.P] = _PAWN_CAPTURE

# squares between rook or bishop from-to position (to check whether they are empty when necessary)
_SQUARES_BETWEEN = np.zeros((36, 36, 36), np.float32)
for f, t in zip(*np.nonzero(_ROOK | _BISHOP)):
    n = max(abs(_HORIZONTAL_DISTANCES[f, t]), abs(_VERTICAL_DISTANCES[f, t]))
    _SQUARES_BETWEEN[f, t, f + np.arange(1, n) * (np.sign(_HORIZONTAL_DISTANCES[f, t]) * 6 + np.sign(_VERTICAL_DISTANCES[f, t]))] = 1

# which figure is dropped and which sqaure for 144 drop scenarios
_DROP_PIECE, _DROP_SQUARE = np.divmod(np.arange(144), 36)
_DROP_ROW_ALLOWED = (_DROP_PIECE != Bank.P) | ((_DROP_SQUARE >= 6) & (_DROP_SQUARE < 30))

# pawn promotion columns, direction (−1 = capture left, 0 = straight, +1 = capture right) per column, resulting piece per column
_PROMO_COLUMN, _PROMO_DIRECTION, _PROMO_PIECE = (x.ravel() for x in np.meshgrid(
    _SQUARES[:6], [-1, 0, 1], [Piece.N_PROMOTED, Piece.B_PROMOTED], indexing="ij"))
_PROMO_FROM_SQUARE = 6 + _PROMO_COLUMN
_PROMO_TO_SQUARE = np.clip(_PROMO_COLUMN + _PROMO_DIRECTION, 0, 5)
_PROMO_TARGET_ON_BOARD = (_PROMO_COLUMN + _PROMO_DIRECTION >= 0) & (_PROMO_COLUMN + _PROMO_DIRECTION < 6)

# available non-drop actions ⊂ {8×K moves,10×2×R moves,8×2×N moves,9×2×B moves, max(9,10)×2×P/R*/N*/B*} = size 82
MAX_BOARD_MOVES = 82

# enumerate all actions
ACTION_FROM_SQUARE = np.concatenate([_SQUARES.repeat(36), _PROMO_FROM_SQUARE, _DROP_SQUARE])
ACTION_TO_SQUARE = np.concatenate([np.tile(_SQUARES, 36), _PROMO_TO_SQUARE, _DROP_SQUARE])
ACTION_PROMOTES_TO = np.concatenate([np.full(1296, Piece.R_PROMOTED), _PROMO_PIECE, np.full(144, Piece.R_PROMOTED)]).astype(np.int8)
ACTION_DROP_PIECE = np.concatenate([np.full(1332, -1), _DROP_PIECE])
N_ACTIONS = len(ACTION_FROM_SQUARE)

(_ATTACKS, _PAWN_PUSH, _SQUARES_BETWEEN, ACTION_FROM_SQUARE, ACTION_TO_SQUARE, ACTION_PROMOTES_TO, ACTION_DROP_PIECE,
 _PROMO_TARGET_ON_BOARD, _DROP_ROW_ALLOWED, _CAPTURED_PIECE_TO_BANK_INDEX, _BANK_INDEX_TO_PIECE) = map(jnp.asarray, (
    _ATTACKS, _PAWN_PUSH, _SQUARES_BETWEEN, ACTION_FROM_SQUARE, ACTION_TO_SQUARE, ACTION_PROMOTES_TO, ACTION_DROP_PIECE,
    _PROMO_TARGET_ON_BOARD, _DROP_ROW_ALLOWED, _CAPTURED_PIECE_TO_BANK_INDEX, _BANK_INDEX_TO_PIECE))

#free up space
del _HORIZONTAL_DISTANCES, _VERTICAL_DISTANCES, _KING, _KNIGHT, _ROOK, _BISHOP, _PAWN_CAPTURE, _PROMO_COLUMN, _PROMO_DIRECTION, _PROMO_PIECE


def has_check(board: jax.Array) -> jax.Array:
    their_view = -board.ravel()[::-1]
    my_king = 35 - jnp.argmax(board.ravel() == Piece.K)
    their_pieces = jnp.maximum(their_view, 0)
    blocked = _SQUARES_BETWEEN[:, my_king] @ (their_view != 0).astype(jnp.float32) > 0
    attackers = _ATTACKS[their_pieces, _SQUARES, my_king] & ~blocked
    return attackers.any()


def _apply(s: BoardState, a: jax.Array) -> BoardState:
    x = s.Board.ravel()
    src, dst, bank_slot = ACTION_FROM_SQUARE[a], ACTION_TO_SQUARE[a], ACTION_DROP_PIECE[a]
    is_drop = bank_slot >= 0
    piece = jnp.where(is_drop, _BANK_INDEX_TO_PIECE[bank_slot], x[src])
    promotes = (piece == Piece.P) & (dst < 6) & ~is_drop
    piece = jnp.where(promotes, ACTION_PROMOTES_TO[a], piece)
    captured = x[dst]
    x = x.at[src].set(jnp.where(is_drop, x[src], 0)).at[dst].set(piece)
    bank = s.PlayerBank.at[_CAPTURED_PIECE_TO_BANK_INDEX[-captured]].add((captured < 0).astype(jnp.int8))
    bank = bank.at[bank_slot].add(-is_drop.astype(jnp.int8))
    return s._replace(Board=x.reshape(6, 6), PlayerBank=bank)


def get_next_state(s: BoardState, a: jax.Array) -> BoardState:
    '''next state from the point of view of whose turn it is now'''
    return _apply(s, a).flip()


def get_legal_actions(s: BoardState) -> jax.Array:
    x = s.Board.ravel()
    empty, enemy, not_mine = x == 0, x < 0, x <= 0
    is_pawn = (x == Piece.P)[:, None]
    blocked = _SQUARES_BETWEEN @ (x != 0).astype(jnp.float32) > 0
    attacks = _ATTACKS[jnp.maximum(x, 0), _SQUARES] & ~blocked
    piece_moves = ~is_pawn & attacks & not_mine
    pawn_captures = is_pawn & attacks & enemy
    pawn_pushes = is_pawn & _PAWN_PUSH & empty
    board_moves = piece_moves | pawn_captures | pawn_pushes
    promotions = board_moves[_PROMO_FROM_SQUARE, _PROMO_TO_SQUARE] & (x[_PROMO_FROM_SQUARE] == Piece.P) & _PROMO_TARGET_ON_BOARD
    drops = (s.PlayerBank[_DROP_PIECE] > 0) & empty[_DROP_SQUARE] & _DROP_ROW_ALLOWED
    candidates = jnp.concatenate([board_moves.ravel(), promotions, drops])
    moves = jnp.nonzero(board_moves.ravel(), size=MAX_BOARD_MOVES, fill_value=1296)[0]
    moves_safe = ~jax.vmap(lambda a: has_check(_apply(s, a).Board))(moves)
    board_safe = jnp.zeros(1296, bool).at[moves].set(moves_safe, mode="drop")
    promo_safe = board_safe[_PROMO_FROM_SQUARE * 36 + _PROMO_TO_SQUARE]
    square_safe = ~jax.vmap(lambda square: has_check(x.at[square].set(Piece.P).reshape(6, 6)))(_SQUARES)
    return candidates & jnp.concatenate([board_safe, promo_safe, square_safe[_DROP_SQUARE]])
