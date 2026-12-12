"""Chess960 tournament bot. Iterative deepening, principal variation search,
alpha-beta pruning and quiescence search under a per-move time budget.
Prioritises forks (double attacks) and queen attacks on / near the enemy king.
"""

import math
from functools import lru_cache
from time import perf_counter

import chess


# --------------------------------------------------------------------------- #
# Constants and switches                                                      #
# --------------------------------------------------------------------------- #
VALUE = (0, 100, 320, 335, 505, 940, 0)
MATE = 40000
INF = 50000
MATE_BOUND = MATE - 512          # |score| above this means "forced mate"
MAX_DEPTH = 64
MAX_PLY = 96
MAX_QS_DEPTH = 10
TIME_FRACTION = 0.80             # share of time_limit the search may use
MAX_GAME_PLIES = 200             # the arena's game-length cap (as in v1)
TEMPO = 10
TT_LIMIT = 32_768
RFP_MARGIN = 110                 # reverse futility margin per remaining ply
FUT_MARGIN = (0, 150, 320)       # futility margin by remaining depth
ASPIRATION = 45

USE_TT = True
USE_RFP = True
USE_FUTILITY = True
USE_LMR = True
USE_CHECK_EXT = True
USE_KILLERS = True
USE_HISTORY = True
USE_ASPIRATION = True
USE_DELTA = True
USE_MOBILITY = True
USE_MOPUP = True
USE_FORKS = True                 # prioritise double attacks
USE_QUEEN_PRESSURE = True        # prioritise queen attacks on / near the enemy king
USE_SIMPLIFY = True              # when well ahead in material, prefer trading pieces
SIMPLIFY_FROM = 200              # material lead (centipawns) where the bonus starts (2 points)
SIMPLIFY_WEIGHT = 4              # centipawns per missing phase unit, per step of lead
SIMPLIFY_CAP = 200               # upper limit on the bonus (each trade is worth far less than a pawn)
USE_TRAPS = False                 # penalise pieces with no safe square that are (about to be) attacked
TRAP_MAX_MOVES = 5               # only pieces with this few moves are checked (speed)
USE_SNIPER = True                # trade off well-placed enemy bishops / provoke the trade
SNIPER_MIN = 14                  # minimum placement score for a bishop to count as a sniper
SNIPER_TRADE_BONUS = 40          # root bonus for bishop-takes-sniper (half for offering the trade)
SNIPER_TARGET = (0, 0, 6, 6, 9, 14, 12)   # value of attacking an enemy N, B, R, Q, K (index = piece type)
LONG_DIAGS = 0                   # squares on the two main diagonals (a1-h8, a8-h1)
for _sq in chess.SQUARES:
    if chess.square_file(_sq) == chess.square_rank(_sq) or chess.square_file(_sq) + chess.square_rank(_sq) == 7:
        LONG_DIAGS |= chess.BB_SQUARES[_sq]

FORK_MARGIN = 150                # a fork target must be worth this much more than the forker, or be loose
QUEEN_RING_WEIGHT = 6            # eval: centipawns per king-ring square the queen attacks
# Move-ordering scores. Captures are 50_000+, pawn threats 45_000, killers 40_000.
QUEEN_CHECK_ORDER = 47_000
FORK_ORDER = 46_000
QUEEN_NEAR_ORDER = 44_000        # plus 20 per king-ring square attacked

EXACT, LOWER, UPPER = 0, 1, 2
PROMO_RANK = {True: chess.BB_RANK_7, False: chess.BB_RANK_2}
NOT_A = ~chess.BB_FILE_A & chess.BB_ALL
NOT_H = ~chess.BB_FILE_H & chess.BB_ALL

TT = [None] * TT_LIMIT           # one verified position per slot
HISTORY = [[0] * 4096, [0] * 4096]   # HISTORY[colour][from * 64 + to]
LAST_INFO = {}                   # filled by every search; used by the report/tests


class SearchExpired(Exception):
    """Unwind the whole recursion as soon as the clock (or node budget) runs out."""


# --------------------------------------------------------------------------- #
# Evaluation                                                                  #
# --------------------------------------------------------------------------- #
def _square_bonus(piece, square):
    """Square is oriented so the player's pawns advance to higher ranks."""
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    file_centre = min(file, 7 - file)
    rank_centre = min(rank, 7 - rank)
    centre = file_centre + rank_centre
    if piece == chess.PAWN:
        return 3 * rank + 3 * file_centre + 5 * min(rank, 3) * (file_centre >= 2)
    if piece == chess.KNIGHT:
        return 10 * centre - 14 * (rank == 0)
    if piece == chess.BISHOP:
        return 5 * centre - 12 * (rank == 0)
    if piece == chess.ROOK:
        return 3 * file_centre + 15 * (rank == 6)
    if piece == chess.QUEEN:
        return 2 * centre
    return 0


# TABLE[colour][piece][square]; index 0 = black (mirrored with ^ 56), 1 = white.
TABLE = tuple(
    tuple(tuple(VALUE[piece] + _square_bonus(piece, sq if color else sq ^ 56)
                for sq in chess.SQUARES) for piece in range(7))
    for color in (chess.BLACK, chess.WHITE)
)


@lru_cache(maxsize=16384)
def _piece_score(color, piece, mask):
    table = TABLE[color][piece]
    return sum(table[square] for square in chess.scan_forward(mask))


@lru_cache(maxsize=8192)
def _pawn_score(white, black):
    """Doubled, isolated and passed pawns (cached on the two pawn bitboards)."""
    score = 0
    for pawns, enemies, direction in ((white, black, 1), (black, white, -1)):
        for file, column in enumerate(chess.BB_FILES):
            own = pawns & column
            if not own:
                continue
            neighbours = 0
            if file > 0:
                neighbours |= chess.BB_FILES[file - 1]
            if file < 7:
                neighbours |= chess.BB_FILES[file + 1]
            count = own.bit_count()
            bonus = -14 * (count - 1) - 9 * count * (not (pawns & neighbours))
            lead = own.bit_length() - 1 if direction == 1 else chess.lsb(own)
            rank = chess.square_rank(lead)
            progress = rank if direction == 1 else 7 - rank
            ahead = ((chess.BB_ALL << (8 * (rank + 1))) if direction == 1
                     else (1 << (8 * rank)) - 1)
            if not (enemies & (column | neighbours) & ahead):
                bonus += (0, 5, 9, 16, 28, 50, 88, 0)[progress]
            score += direction * bonus
    return score


@lru_cache(maxsize=8192)
def _rook_files(white_rooks, black_rooks, white_pawns, black_pawns):
    """+20 for a rook on an open file, +10 on a half-open file."""
    score = 0
    for rooks, own, enemy, sign in ((white_rooks, white_pawns, black_pawns, 1),
                                    (black_rooks, black_pawns, white_pawns, -1)):
        for square in chess.scan_forward(rooks):
            column = chess.BB_FILES[square & 7]
            if not own & column:
                score += sign * (10 if enemy & column else 20)
    return score


def _king_score(board, color, phase):
    square = board.king(color)
    if square is None:
        return 0
    file = chess.square_file(square)
    relative_rank = chess.square_rank(square if color else square ^ 56)
    centre = min(file, 7 - file) + min(relative_rank, 7 - relative_rank)
    pawns = board.pawns & board.occupied_co[color]
    shield = (chess.BB_KING_ATTACKS[square] & pawns).bit_count()
    shelter = 10 * shield - 7 * min(relative_rank, 4) - 5 * min(file, 7 - file)
    return (phase * shelter + (24 - phase) * 9 * centre) // 24


def _pawn_pushes_attacking_minors(board, color):
    """Pawn destination squares that would attack an opposing knight or bishop."""
    pawns = board.pawns & board.occupied_co[color]
    targets = (board.knights | board.bishops) & board.occupied_co[not color]
    empty = chess.BB_ALL ^ board.occupied
    if color:
        single = (pawns << 8) & empty
        double = ((single & chess.BB_RANK_3) << 8) & empty
        attacks_from = ((targets & NOT_A) >> 9) | ((targets & NOT_H) >> 7)
    else:
        single = (pawns >> 8) & empty
        double = ((single & chess.BB_RANK_6) >> 8) & empty
        attacks_from = ((targets & NOT_A) << 7) | ((targets & NOT_H) << 9)
    return (single | double) & attacks_from


# --------------------------------------------------------------------------- #
# Tactical priorities: forks (double attacks) and queen pressure on the king  #
# --------------------------------------------------------------------------- #
def _attacks_after(piece, color, frm, to, occupied):
    """Squares `piece` would attack from `to` once the move frm -> to is played."""
    if piece == chess.KNIGHT:
        return chess.BB_KNIGHT_ATTACKS[to]
    if piece == chess.PAWN:
        return chess.BB_PAWN_ATTACKS[color][to]
    occupied = (occupied & ~chess.BB_SQUARES[frm]) | chess.BB_SQUARES[to]
    mask = 0
    if piece != chess.ROOK:      # bishop or queen
        mask |= chess.BB_DIAG_ATTACKS[to][chess.BB_DIAG_MASKS[to] & occupied]
    if piece != chess.BISHOP:    # rook or queen
        mask |= (chess.BB_RANK_ATTACKS[to][chess.BB_RANK_MASKS[to] & occupied]
                 | chess.BB_FILE_ATTACKS[to][chess.BB_FILE_MASKS[to] & occupied])
    return mask


def _is_safe(board, square, worth, us):
    """True if our piece of value `worth` on `square` cannot be captured at a profit."""
    attackers = board.attackers_mask(not us, square)
    if not attackers:
        return True
    if not board.is_attacked_by(us, square):
        return False
    for sq in chess.scan_forward(attackers & ~board.kings):
        if VALUE[board.piece_type_at(sq)] < worth:
            return False
    return True


def _fork_after_push(board, move, piece):
    """Call right after board.push(move). `piece` is the mover's type before the move
    (never a king). True if that piece now attacks two or more worthwhile targets
    (the king always counts) and cannot be captured at a profit."""
    to = move.to_square
    them = board.turn
    hits = board.attacks_mask(to) & board.occupied_co[them]
    if hits.bit_count() < 2:
        return False
    worth = VALUE[piece]
    targets = 0
    for square in chess.scan_forward(hits):
        target = board.piece_type_at(square)
        if (target == chess.KING or VALUE[target] >= worth + FORK_MARGIN
                or (target != chess.PAWN and not board.is_attacked_by(them, square))):
            targets += 1
            if targets == 2:
                break
    return targets >= 2 and _is_safe(board, to, worth, not them)


def _queen_near_king_after_push(board, move):
    """Call right after a queen move: it hits 2+ squares around the enemy king, safely."""
    them = board.turn
    king = board.king(them)
    if king is None:
        return False
    to = move.to_square
    hits = board.attacks_mask(to) & chess.BB_KING_ATTACKS[king]
    return hits.bit_count() >= 2 and _is_safe(board, to, VALUE[chess.QUEEN], not them)


def _tactical_after_push(board, move, piece):
    """Fork, or queen pressing on the king's ring (checks are handled separately)."""
    if USE_FORKS and _fork_after_push(board, move, piece):
        return True
    return (USE_QUEEN_PRESSURE and piece == chess.QUEEN
            and _queen_near_king_after_push(board, move))


def _tactic_order(board, move, piece, king_bb, ring):
    """Move-ordering score (before the move is played) for a quiet queen attack on the
    king or a fork; 0 if the move is neither. `piece` is never a king."""
    turn = board.turn
    to = move.to_square
    attacks = _attacks_after(piece, turn, move.from_square, to, board.occupied)
    score = 0
    if USE_QUEEN_PRESSURE and piece == chess.QUEEN and king_bb:
        if attacks & king_bb:
            return QUEEN_CHECK_ORDER
        near = (attacks & ring).bit_count()
        if near >= 2 and _is_safe(board, to, VALUE[chess.QUEEN], turn):
            score = QUEEN_NEAR_ORDER + 20 * near
    if USE_FORKS and (attacks & board.occupied_co[not turn]).bit_count() >= 2:
        board.push(move)                 # rare: only moves that already hit 2+ enemy pieces
        try:
            forked = _fork_after_push(board, move, piece)
        finally:
            board.pop()
        if forked:
            score = max(score, FORK_ORDER)
    return score


# --------------------------------------------------------------------------- #
# Trapped pieces and sniper bishops                                           #
# --------------------------------------------------------------------------- #
def _cheapest_attacker(board, square, color):
    """Value of the cheapest non-king piece of `color` attacking `square` (None if none)."""
    best = None
    for sq in chess.scan_forward(board.attackers_mask(color, square) & ~board.kings):
        value = VALUE[board.piece_type_at(sq)]
        if best is None or value < best:
            best = value
    return best


def _escape_squares(board, square, piece, color):
    """How many squares the piece can move to without losing material (rough exchange check)."""
    own = board.occupied_co[color]
    worth = VALUE[piece]
    me = chess.BB_SQUARES[square]
    safe = 0
    for dest in chess.scan_forward(board.attacks_mask(square) & ~own):
        if not board.attackers_mask(not color, dest):
            safe += 1
            continue
        victim = board.piece_type_at(dest)
        if victim is not None and VALUE[victim] >= worth:      # trade or better
            safe += 1
            continue
        cheapest = _cheapest_attacker(board, dest, not color)
        defended = board.attackers_mask(color, dest) & ~me
        if cheapest is None:                                   # only the enemy king attacks it
            safe += bool(defended)
        elif defended and cheapest >= worth:
            safe += 1
    return safe


def _pawn_push_squares(board, color):
    """Squares that a pawn of `color` can reach with a single or double push."""
    pawns = board.pawns & board.occupied_co[color]
    empty = chess.BB_ALL & ~board.occupied
    if color:
        single = (pawns << 8) & empty
        double = ((((pawns & chess.BB_RANK_2) << 8) & empty) << 8) & empty
    else:
        single = (pawns >> 8) & empty
        double = ((((pawns & chess.BB_RANK_7) >> 8) & empty) >> 8) & empty
    return (single | double) & chess.BB_ALL


def _can_remove_attacker(board, color, me, attackers):
    """A single attacker that we can capture for free (or for an even trade)."""
    if attackers & (attackers - 1):
        return False
    target = chess.lsb(attackers)
    capturers = board.attackers_mask(color, target) & ~me
    if not capturers:
        return False
    if not board.attackers_mask(not color, target):
        return True
    cheapest = _cheapest_attacker(board, target, color)
    return cheapest is not None and cheapest <= VALUE[board.piece_type_at(target)]


def _trap_penalty(board, color):
    """Penalty (>= 0) for `color`'s knights, bishops, rooks and queens that have no safe
    square and are attacked, or can be attacked by a pawn push next move."""
    enemy = not color
    enemy_pawns = board.pawns & board.occupied_co[enemy]
    if not enemy_pawns:
        return 0
    # Cheap filter: only pieces standing where an enemy pawn attacks now or after one push.
    pushes = _pawn_push_squares(board, enemy)
    watched = enemy_pawns | pushes
    if enemy:
        danger = ((watched & NOT_A) << 7 | (watched & NOT_H) << 9) & chess.BB_ALL
    else:
        danger = (watched & NOT_A) >> 9 | (watched & NOT_H) >> 7
    pieces = (board.knights | board.bishops | board.rooks | board.queens) & board.occupied_co[color] & danger
    if not pieces:
        return 0
    own = board.occupied_co[color]
    owner_to_move = board.turn == color
    penalty = 0
    for piece in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        for square in chess.scan_forward(board.pieces_mask(piece, color) & pieces):
            if (board.attacks_mask(square) & ~own).bit_count() > TRAP_MAX_MOVES:
                continue
            if _escape_squares(board, square, piece, color):
                continue
            worth = VALUE[piece]
            me = chess.BB_SQUARES[square]
            attackers = board.attackers_mask(enemy, square)
            if attackers:
                cheapest = _cheapest_attacker(board, square, enemy)
                defended = board.attackers_mask(color, square) & ~me
                if cheapest is not None and (cheapest < worth or not defended):
                    # Attacked at a loss and nowhere to go. If the enemy is to move,
                    # quiescence search already sees the capture.
                    if owner_to_move and not _can_remove_attacker(board, color, me, attackers):
                        penalty += (worth - cheapest) * 3 // 4
                    continue
            # Not attacked yet: can an enemy pawn push attack it (and not be captured)?
            for push in chess.scan_forward(chess.BB_PAWN_ATTACKS[color][square] & pushes):
                if not board.attackers_mask(color, push):
                    penalty += worth // 12 if owner_to_move else worth // 4
                    break
    return penalty


def _bishop_sniper(board, square, color):
    """Placement score of a bishop: long diagonal, plus enemy pieces it attacks or x-rays."""
    attacks = board.attacks_mask(square)
    targets = board.occupied_co[not color] & ~board.pawns
    score = 10 if chess.BB_SQUARES[square] & LONG_DIAGS else 0
    for target in chess.scan_forward(attacks & targets):
        score += SNIPER_TARGET[board.piece_type_at(target)]
    # x-ray: look through the first blocker on each diagonal
    xray = chess.BB_DIAG_ATTACKS[square][chess.BB_DIAG_MASKS[square] & (board.occupied & ~attacks)] & ~attacks
    for target in chess.scan_forward(xray & targets):
        score += SNIPER_TARGET[board.piece_type_at(target)] // 2
    return score


def _sniper_trade_bonus(board, move):
    """Root bonus (>= 0) for bishop-takes-sniper, or a bishop move that offers the trade."""
    if (not USE_SNIPER or move.drop or type(board) is not chess.Board
            or board.piece_type_at(move.from_square) != chess.BISHOP):
        return 0
    color = board.turn
    if board.is_capture(move):
        if board.piece_type_at(move.to_square) != chess.BISHOP:
            return 0
        theirs = _bishop_sniper(board, move.to_square, not color)
        mine = _bishop_sniper(board, move.from_square, color)
        return SNIPER_TRADE_BONUS if theirs >= SNIPER_MIN and theirs >= mine else 0
    board.push(move)
    try:
        to = move.to_square
        mine = _bishop_sniper(board, to, color)
        if not _is_safe(board, to, VALUE[chess.BISHOP], color):
            return 0
        for square in chess.scan_forward(board.attacks_mask(to) & board.bishops
                                         & board.occupied_co[board.turn]):
            theirs = _bishop_sniper(board, square, board.turn)
            if theirs >= SNIPER_MIN and theirs >= mine:
                return SNIPER_TRADE_BONUS // 2
        return 0
    finally:
        board.pop()


def _mobility(board, white_pawns, black_pawns, phase):
    """Knight/bishop/rook mobility, ignoring own pawns and enemy-pawn-attacked squares."""
    white_pawn_attacks = (((white_pawns & NOT_A) << 7) | ((white_pawns & NOT_H) << 9)) & chess.BB_ALL
    black_pawn_attacks = ((black_pawns & NOT_A) >> 9) | ((black_pawns & NOT_H) >> 7)
    score = 0
    opening = max(0, phase - 12)
    for color, sign, area in ((True, 1, ~(white_pawns | black_pawn_attacks)),
                              (False, -1, ~(black_pawns | white_pawn_attacks))):
        own = board.occupied_co[color]
        # A knight immediately in front of a home d/e pawn can delay development.
        home_pawns = (white_pawns & chess.BB_RANK_2 if color
                      else black_pawns & chess.BB_RANK_7)
        central_pawns = home_pawns & (chess.BB_FILE_D | chess.BB_FILE_E)
        blocked = (central_pawns << 8) if color else (central_pawns >> 8)
        # Actual pawn attacks matter more than attractive central squares.
        enemy_attacks = black_pawn_attacks if color else white_pawn_attacks
        pushes = _pawn_pushes_attacking_minors(board, not color)
        threatened_next = 0
        for target in chess.scan_forward(pushes):
            threatened_next |= chess.BB_PAWN_ATTACKS[not color][target]
        for square in chess.scan_forward(board.knights & own):
            destinations = chess.BB_KNIGHT_ATTACKS[square] & area & ~own
            count = destinations.bit_count()
            score += sign * (4 * (count - 3) - 8 * max(0, 3 - count))
            knight = chess.BB_SQUARES[square]
            if knight & enemy_attacks:
                score -= sign * (38 + 12 * max(0, 3 - count))
            elif knight & threatened_next:
                score -= sign * (12 + 9 * max(0, 3 - count))
            if chess.BB_SQUARES[square] & blocked:
                score -= sign * 42
        # A central pawn step often develops a second piece by opening a diagonal.
        # Count home pawns only in the high-material phase.
        if opening:
            score -= sign * opening * 2 * central_pawns.bit_count()
        for square in chess.scan_forward(board.bishops & own):
            destinations = board.attacks_mask(square) & area & ~own
            mobility = destinations.bit_count()
            score += sign * 3 * (mobility - 5)
            bishop = chess.BB_SQUARES[square]
            if bishop & (enemy_attacks | threatened_next):
                # Pawn captures and advances can gain time on an exposed bishop.
                # An attacked bishop with few usable exits is especially vulnerable.
                pressure = 24 if bishop & enemy_attacks else 12
                score -= sign * (pressure + 7 * max(0, 4 - mobility))
        for square in chess.scan_forward(board.rooks & own):
            score += sign * 2 * ((board.attacks_mask(square) & area).bit_count() - 5)
    return score


def _king_pressure(board, defender):
    """Count coordinated attacks into the defending king's immediate ring.
    Attacks made by a queen (especially a close one) count extra."""
    king = board.king(defender)
    if king is None:
        return 0
    ring = chess.BB_KING_ATTACKS[king]
    attackers = board.occupied_co[not defender]
    pieces = (board.knights | board.bishops | board.rooks | board.queens) & attackers
    units = 0
    involved = 0
    seen = 0
    overlap = 0
    queen_bonus = 0
    for square in chess.scan_forward(pieces):
        hits = board.attacks_mask(square) & ring
        if hits:
            involved += 1
            units += hits.bit_count()
            overlap |= hits & seen
            seen |= hits
            if USE_QUEEN_PRESSURE and board.queens & chess.BB_SQUARES[square]:
                queen_bonus += (QUEEN_RING_WEIGHT * hits.bit_count()
                                + 4 * max(0, 4 - chess.square_distance(square, king)))
    return 5 * units * min(involved, 3) + 18 * overlap.bit_count() + queen_bonus


def _mop_up(board, strong):
    """Drive the weaker king to the edge/corner and bring our king closer."""
    weak_king, strong_king = board.king(not strong), board.king(strong)
    if weak_king is None or strong_king is None:
        return 0
    file, rank = chess.square_file(weak_king), chess.square_rank(weak_king)
    edge = (3 - min(file, 7 - file)) + (3 - min(rank, 7 - rank))      # 0 centre .. 6 corner
    return 10 * edge + 4 * (7 - chess.square_distance(strong_king, weak_king))


def _evaluate(board):
    """Static evaluation in centipawns from the side to move's point of view."""
    white = board.occupied_co[True]
    black = board.occupied_co[False]
    pawns, knights, bishops = board.pawns, board.knights, board.bishops
    rooks, queens = board.rooks, board.queens
    white_pawns, black_pawns = pawns & white, pawns & black

    score = _pawn_score(white_pawns, black_pawns)
    score += _rook_files(rooks & white, rooks & black, white_pawns, black_pawns)
    score += _piece_score(True, 1, white_pawns) - _piece_score(False, 1, black_pawns)
    score += _piece_score(True, 2, knights & white) - _piece_score(False, 2, knights & black)
    score += _piece_score(True, 3, bishops & white) - _piece_score(False, 3, bishops & black)
    score += _piece_score(True, 4, rooks & white) - _piece_score(False, 4, rooks & black)
    score += _piece_score(True, 5, queens & white) - _piece_score(False, 5, queens & black)
    score += 28 * (((bishops & white).bit_count() >= 2) - ((bishops & black).bit_count() >= 2))
    phase = min(24, (knights | bishops).bit_count() + 2 * rooks.bit_count()
                + 4 * queens.bit_count())
    score += _king_score(board, True, phase) - _king_score(board, False, phase)
    if USE_MOBILITY:
        score += _mobility(board, white_pawns, black_pawns, phase)
    if USE_TRAPS:
        score += _trap_penalty(board, False) - _trap_penalty(board, True)

    if board.queens and phase >= 6:
        score += _king_pressure(board, False) - _king_pressure(board, True)

    if USE_SIMPLIFY:
        # Well ahead in material: fewer pieces on the board favours the side that is ahead.
        # Only while the leader can still win (has pawns, or a rook/queen).
        material = (100 * (white_pawns.bit_count() - black_pawns.bit_count())
                    + 320 * ((knights & white).bit_count() - (knights & black).bit_count())
                    + 335 * ((bishops & white).bit_count() - (bishops & black).bit_count())
                    + 505 * ((rooks & white).bit_count() - (rooks & black).bit_count())
                    + 940 * ((queens & white).bit_count() - (queens & black).bit_count()))
        advantage = abs(material)
        if advantage >= SIMPLIFY_FROM:
            lead = white if material > 0 else black
            if pawns & lead or (rooks | queens) & lead:
                factor = max(1, min(2, advantage // 100 - 1))     # 2 points -> 1, 3+ points -> 2
                bonus = min(SIMPLIFY_CAP, SIMPLIFY_WEIGHT * factor * (24 - phase))
                score += bonus if material > 0 else -bonus

    if phase <= 8:
        # A side with no pawns and less than a rook of material cannot win.
        lead = white if score > 0 else black
        if not pawns & lead:
            material = (320 * (knights & lead).bit_count() + 335 * (bishops & lead).bit_count()
                        + 505 * (rooks & lead).bit_count() + 940 * (queens & lead).bit_count())
            if material < 500:
                score = int(score / 4)
        if USE_MOPUP and (score > 250 or score < -250):
            mop = _mop_up(board, score > 0)
            score += mop if score > 0 else -mop
    return (score if board.turn else -score) + TEMPO


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #
def _key(board):
    return (board.pawns, board.knights, board.bishops, board.rooks, board.queens,
            board.kings, board.occupied_co[True], board.turn, board.castling_rights,
            board.ep_square)


def _probe(key):
    entry = TT[hash(key) % TT_LIMIT]
    if entry is not None and entry[0] == key:
        return entry
    return None


def _terminal(board, ply, has_move):
    """Resolve the actual game result before pruning or static evaluation."""
    if not has_move or board.is_variant_end():
        result = board.outcome()
        if result is None or result.winner is None:
            return 0
        return MATE - ply if result.winner == board.turn else ply - MATE
    if (len(board.move_stack) >= MAX_GAME_PLIES or board.is_fifty_moves()
            or board.is_insufficient_material()
            or (board.halfmove_clock >= 8 and board.is_repetition(3))):
        return 0
    return None


LMR = [[0] * 64 for _ in range(64)]
for _d in range(1, 64):
    for _m in range(1, 64):
        LMR[_d][_m] = int(0.75 + math.log(_d) * math.log(_m) / 2.25)


def _pv_from_tt(board, first, length=10):
    """Rebuild a principal variation by following the transposition table."""
    line, pushed = [first], 0
    board.push(first)
    pushed += 1
    while len(line) < length:
        entry = _probe(_key(board))
        move = entry[4] if entry else None
        if move is None or not board.is_legal(move):
            break
        line.append(move)
        board.push(move)
        pushed += 1
    for _ in range(pushed):
        board.pop()
    return line


# --------------------------------------------------------------------------- #
# Search                                                                      #
# --------------------------------------------------------------------------- #
class Search:
    def __init__(self, deadline, max_nodes=0):
        self.deadline = deadline
        self.max_nodes = max_nodes
        self.killers = [[None, None] for _ in range(MAX_PLY + 2)]
        self.nodes = 0
        self.depth_limit = 1
        self.ext_limit = 8
        # statistics (reported in LAST_INFO)
        self.qnodes = self.tt_hits = self.tt_cuts = self.rfp = 0
        self.fut = self.lmr = self.lmr_re = self.ext = self.killer_cuts = 0
        self.delta = self.beta_cuts = self.first_move_cuts = 0

    # -- clock ------------------------------------------------------------- #
    def check_limits(self):
        if perf_counter() >= self.deadline or (self.max_nodes and self.nodes >= self.max_nodes):
            raise SearchExpired

    # -- move ordering ----------------------------------------------------- #
    def order(self, board, moves, tt_move, ply):
        """Sort ``moves`` in place, best first."""
        turn = board.turn
        enemy = board.occupied_co[not turn]
        ep = board.ep_square
        tables = TABLE[turn]
        hist = HISTORY[turn]
        k1, k2 = self.killers[ply]
        piece_at = board.piece_type_at

        pawn_targets = _pawn_pushes_attacking_minors(board, turn)
        enemy_king = board.king(not turn)
        king_bb = chess.BB_SQUARES[enemy_king] if enemy_king is not None else 0
        ring = chess.BB_KING_ATTACKS[enemy_king] if enemy_king is not None else 0
        tactics = USE_FORKS or USE_QUEEN_PRESSURE

        def priority(move):
            if move == tt_move:
                return 1_000_000
            frm, to = move.from_square, move.to_square
            if move.drop:
                return tables[move.drop][to] - VALUE[move.drop]
            piece = piece_at(frm)
            if move.promotion:
                return 90_000 + VALUE[move.promotion]
            if (1 << to) & enemy or (piece == 1 and to == ep):
                victim = piece_at(to) or 1
                return 50_000 + 10 * VALUE[victim] - VALUE[piece]
            if piece == chess.PAWN and chess.BB_SQUARES[to] & pawn_targets:
                return 45_000
            if tactics and piece != chess.KING:
                bonus = _tactic_order(board, move, piece, king_bb, ring)
                if bonus:
                    return bonus
            if move == k1:
                return 40_000
            if move == k2:
                return 39_999
            table = tables[piece]
            score = table[to] - table[frm]
            if USE_HISTORY:
                score += hist[frm * 64 + to]
            if piece == 6 and board.is_castling(move):
                score += 60
            return score

        moves.sort(key=priority, reverse=True)

    def reward(self, board, move, quiets, depth, ply):
        """A quiet move caused a beta cutoff: remember it (killer + history)."""
        if USE_KILLERS:
            slot = self.killers[ply]
            if slot[0] != move:
                slot[1] = slot[0]
                slot[0] = move
        if USE_HISTORY:
            table = HISTORY[board.turn]
            bonus = min(depth * depth, 256)
            for tried, sign in [(move, 1)] + [(m, -1) for m in quiets]:
                index = tried.from_square * 64 + tried.to_square
                value = table[index]
                table[index] = value + sign * bonus - value * bonus // 16384

    # -- quiescence -------------------------------------------------------- #
    def qsearch(self, board, alpha, beta, ply, qdepth):
        self.nodes += 1
        self.qnodes += 1
        if self.nodes % 8 == 0:
            self.check_limits()
        turn = board.turn
        terminal = _terminal(board, ply, next(iter(board.legal_moves), None) is not None)
        if terminal is not None:
            return terminal
        in_check = board.is_check()
        if ply >= MAX_PLY or qdepth >= MAX_QS_DEPTH:
            return _evaluate(board)
        if in_check:
            moves = list(board.legal_moves)
            best = -INF
            stand = None
        else:
            stand = _evaluate(board)
            if stand >= beta:
                return stand
            best = stand
            alpha = max(alpha, stand)
            moves = list(board.generate_legal_captures())
            promoting_pawns = board.pawns & board.occupied_co[turn] & PROMO_RANK[turn]
            if promoting_pawns:
                moves.extend(move for move in board.generate_legal_moves(from_mask=promoting_pawns)
                             if move.promotion and not board.is_capture(move))

            # At the first tactical ply also consider quiet direct major-piece checks.
            # Reverse rays from the king narrow the list before legal generation.
            if qdepth == 0 and (board.rooks | board.queens) & board.occupied_co[turn]:
                enemy_king = board.king(not turn)
                if enemy_king is not None:
                    rank_rays = chess.BB_RANK_ATTACKS[enemy_king][chess.BB_RANK_MASKS[enemy_king] & board.occupied]
                    file_rays = chess.BB_FILE_ATTACKS[enemy_king][chess.BB_FILE_MASKS[enemy_king] & board.occupied]
                    diag_rays = chess.BB_DIAG_ATTACKS[enemy_king][chess.BB_DIAG_MASKS[enemy_king] & board.occupied]
                    own = board.occupied_co[turn]
                    for pieces, rays in ((board.rooks, rank_rays | file_rays),
                                         (board.queens, rank_rays | file_rays | diag_rays)):
                        for move in board.generate_legal_moves(from_mask=pieces & own,
                                                              to_mask=rays & ~board.occupied):
                            if board.gives_check(move):
                                moves.append(move)

        def mvv_lva(move):
            if move.drop:
                return 0
            victim = board.piece_type_at(move.to_square) or chess.PAWN
            attacker = board.piece_type_at(move.from_square)
            return 10 * VALUE[victim] - VALUE[attacker] + VALUE[move.promotion or 0]

        moves.sort(key=mvv_lva, reverse=True)
        for move in moves:
            if USE_DELTA and not in_check and not move.promotion:
                victim = board.piece_type_at(move.to_square) or chess.PAWN
                if stand + VALUE[victim] + 200 < alpha and not board.gives_check(move):
                    self.delta += 1
                    continue
            board.push(move)
            score = -self.qsearch(board, -beta, -alpha, ply + 1, qdepth + 1)
            board.pop()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
        return best

    # -- main search ------------------------------------------------------- #
    def visit(self, board, depth, alpha, beta, ply):
        self.nodes += 1
        if self.nodes % 8 == 0:
            self.check_limits()
        in_check = board.is_check()
        if in_check and USE_CHECK_EXT and ply < self.ext_limit:
            depth += 1
            self.ext += 1
        if depth <= 0:
            return self.qsearch(board, alpha, beta, ply, 0)
        moves = list(board.legal_moves)
        terminal = _terminal(board, ply, bool(moves))
        if terminal is not None:
            return terminal
        if ply >= MAX_PLY:
            return _evaluate(board)
        key = _key(board)
        # --- transposition table ----------------------------------------- #
        tt_move = None
        entry = _probe(key) if USE_TT else None
        if entry is not None:
            self.tt_hits += 1
            _, e_depth, e_flag, e_score, tt_move, game_ply, fresh = entry
            # After a pawn move or capture, earlier positions cannot repeat.
            if (type(board) is chess.Board and fresh and board.halfmove_clock == 0
                    and game_ply == len(board.move_stack)
                    and e_depth >= depth):
                if e_score > MATE_BOUND:
                    e_score -= ply
                elif e_score < -MATE_BOUND:
                    e_score += ply
                if (e_flag == EXACT or (e_flag == LOWER and e_score >= beta)
                        or (e_flag == UPPER and e_score <= alpha)):
                    self.tt_cuts += 1
                    return e_score

        pv_node = beta - alpha > 1
        futile = False
        if (not in_check and not pv_node
                and ((USE_RFP and depth <= 3 and abs(beta) < MATE_BOUND)
                     or (USE_FUTILITY and depth <= 2 and abs(alpha) < MATE_BOUND))):
            static = _evaluate(board)
            if USE_RFP and depth <= 3 and abs(beta) < MATE_BOUND:
                margin = RFP_MARGIN * depth
                if static - margin >= beta:              # so far ahead that even losing
                    self.rfp += 1                        # `margin` still beats beta
                    return static - margin
            futile = (USE_FUTILITY and depth <= 2 and abs(alpha) < MATE_BOUND
                      and static + FUT_MARGIN[depth] <= alpha)

        # --- generate, order, search -------------------------------------- #
        self.order(board, moves, tt_move, ply)
        k1, k2 = self.killers[ply]

        orig_alpha = alpha
        best = -INF
        best_move = None
        quiets = []
        pawn_targets = _pawn_pushes_attacking_minors(board, board.turn)
        for i, move in enumerate(moves):
            quiet = not (move.promotion or board.is_capture(move))
            pawn_threat = (chess.BB_SQUARES[move.from_square] & board.pawns
                           and chess.BB_SQUARES[move.to_square] & pawn_targets)
            mover = (board.piece_type_at(move.from_square)
                     if i and quiet and not pawn_threat else None)
            board.push(move)
            gives_check = board.is_check()
            # Forks and queen pressure on the king are never reduced or pruned.
            tactical = (bool(mover) and mover != chess.KING and not gives_check
                        and (futile or depth >= 3)
                        and _tactical_after_push(board, move, mover))
            if futile and i and quiet and not pawn_threat and not tactical and not gives_check and best > -MATE_BOUND:
                board.pop()                              # hopeless quiet move: skip
                self.fut += 1
                continue
            if i == 0:
                score = -self.visit(board, depth - 1, -beta, -alpha, ply + 1)
            else:
                reduction = 0
                if (USE_LMR and depth >= 3 and i >= 3 and quiet and not pawn_threat
                        and not tactical and not in_check and not gives_check):
                    reduction = LMR[min(depth, 63)][min(i, 63)]
                    if pv_node:
                        reduction -= 1
                    if move == k1 or move == k2:
                        reduction -= 1
                    reduction = max(0, min(reduction, depth - 2))
                if reduction:
                    self.lmr += 1
                score = -self.visit(board, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1)
                if reduction and score > alpha:          # reduced search was surprising
                    self.lmr_re += 1
                    score = -self.visit(board, depth - 1, -alpha - 1, -alpha, ply + 1)
                if alpha < score < beta:                 # PVS: real PV move, full window
                    score = -self.visit(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            if score > best:
                best, best_move = score, move
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        self.beta_cuts += 1
                        if i == 0:
                            self.first_move_cuts += 1
                        if quiet:
                            if move == k1 or move == k2:
                                self.killer_cuts += 1
                            self.reward(board, move, quiets, depth, ply)
                        break
            if quiet:
                quiets.append(move)

        if USE_TT:
            flag = UPPER if best <= orig_alpha else LOWER if best >= beta else EXACT
            stored = best
            if stored > MATE_BOUND:
                stored += ply
            elif stored < -MATE_BOUND:
                stored -= ply
            TT[hash(key) % TT_LIMIT] = (key, depth, flag, stored, best_move,
                                        len(board.move_stack), board.halfmove_clock == 0)
        return best


# --------------------------------------------------------------------------- #
# Root                                                                        #
# --------------------------------------------------------------------------- #
def _opening_probe_cost(board, move):
    """Spot a quiet opening raid that lets a defender develop while answering it."""
    if (type(board) is not chess.Board or board.ply() >= 16 or board.is_capture(move)
            or board.gives_check(move) or board.is_check()):
        return 0
    piece = board.piece_type_at(move.from_square)
    if piece not in (chess.KNIGHT, chess.BISHOP, chess.QUEEN):
        return 0
    defender = not board.turn
    flank = chess.BB_FILE_A | chess.BB_FILE_B | chess.BB_FILE_G | chess.BB_FILE_H
    pawns = board.pawns & board.occupied_co[defender] & flank
    new_targets = pawns & ~board.attacks_mask(move.from_square)
    if not new_targets:
        return 0
    board.push(move)
    try:
        attacks = board.attacks_mask(move.to_square) & board.occupied_co[defender]
        if not attacks & new_targets or attacks & ~board.pawns:
            return 0
        targets = list(chess.scan_forward(attacks & new_targets))
        home = chess.BB_RANK_1 if defender else chess.BB_RANK_8
        minors = board.occupied_co[defender] & home & (board.knights | board.bishops)
        bishops = list(chess.scan_forward(minors & board.bishops))
        def activity(square):
            return (board.attacks_mask(square) & ~board.occupied_co[defender]).bit_count()
        before = [activity(square) for square in bishops]
        undefended = [sq for sq in targets if not board.is_attacked_by(defender, sq)]
        for reply in board.generate_legal_moves(from_mask=minors | board.pawns):
            board.push(reply)
            try:
                remaining = board.attacks_mask(move.to_square)
                answered = True
                for sq in targets:
                    target = reply.to_square if sq == reply.from_square else sq
                    if remaining & chess.BB_SQUARES[target]:
                        if sq not in undefended or not board.is_attacked_by(defender, target):
                            answered = False
                            break
                if not answered:
                    continue
                develops = bool(minors & chess.BB_SQUARES[reply.from_square]
                                and not home & chess.BB_SQUARES[reply.to_square])
                opens_bishop = any(activity(sq) > old for sq, old in zip(bishops, before)
                                   if board.piece_type_at(sq) == chess.BISHOP)
                if develops or opens_bishop:
                    return 40
            finally:
                board.pop()
    finally:
        board.pop()
    return 0


def _castled_shield(board):
    """Friendly pawns within two ranks ahead of a king still on its castled wing."""
    color = board.turn
    king = board.king(color)
    if king is None or not board.move_stack or board.has_castling_rights(color):
        return 0
    rank = chess.square_rank(king)
    file = chess.square_file(king)
    forward = 1 if color else -1
    if (rank if color else 7 - rank) > 1:
        return 0
    shield = board.pawns & board.occupied_co[color]
    columns = chess.BB_FILES[file]
    if file:
        columns |= chess.BB_FILES[file - 1]
    if file < 7:
        columns |= chess.BB_FILES[file + 1]
    shield &= columns & (chess.BB_RANKS[rank + forward] | chess.BB_RANKS[rank + 2 * forward])
    if not shield:
        return 0
    replay = board.root()
    for past in board.move_stack:
        if replay.turn == color and replay.is_castling(past):
            destination_file = 6 if replay.is_kingside_castling(past) else 2
            return shield if abs(file - destination_file) <= 1 else 0
        replay.push(past)
    return 0


def _shield_cost(board, move, shield, loose_before):
    """Compare a voluntary shield break with alternatives at the root."""
    if not shield or move.drop:
        return 0
    moving_shield = bool(chess.BB_SQUARES[move.from_square] & shield)
    if moving_shield and board.is_capture(move):
        return 200
    color = board.turn
    board.push(move)
    try:
        targets = shield & board.pawns & board.occupied_co[color]
        if moving_shield:
            targets |= chess.BB_SQUARES[move.to_square]
            if board.has_legal_en_passant():
                return 200
        for square in chess.scan_forward(targets):
            offered = moving_shield and square == move.to_square
            newly_loose = square not in loose_before and not board.is_attacked_by(color, square)
            if (offered or newly_loose) and board.is_attacked_by(not color, square):
                if any(board.generate_legal_captures(to_mask=chess.BB_SQUARES[square])):
                    return 200
        return 0
    finally:
        board.pop()


def _queen_mates(board, queen):
    """Legal mating moves by this queen, with the attacker to move."""
    king = board.king(not board.turn)
    if king is None:
        return False
    # Only direct checks on the enemy king's rays.
    rays = (
        chess.BB_RANK_ATTACKS[king][0] | chess.BB_FILE_ATTACKS[king][0]
        | chess.BB_DIAG_ATTACKS[king][0])
    for check in board.generate_legal_moves(from_mask=queen, to_mask=rays):
        if board.gives_check(check):
            board.push(check)
            try:
                if board.is_checkmate():
                    return True
            finally:
                board.pop()
    return False


def _queen_double_threat(board, search):
    """After a root move, look for a quiet queen attack on a loose piece plus mate."""
    if (type(board) is not chess.Board or board.is_check()
            or len(board.move_stack) + 2 >= MAX_GAME_PLIES or board.halfmove_clock >= 98):
        return 0
    attacker = board.turn
    queens = board.queens & board.occupied_co[attacker]
    if not queens:
        return 0
    defender = not attacker
    targets = board.occupied_co[defender] & (board.knights | board.bishops | board.rooks)
    loose = 0
    for square in chess.scan_forward(targets):
        if not board.is_attacked_by(defender, square):
            loose |= chess.BB_SQUARES[square]
    if not loose:
        return 0
    for move in board.generate_legal_moves(from_mask=queens, to_mask=~board.occupied):
        search.check_limits()
        attacks = _attacks_after(chess.QUEEN, attacker, move.from_square, move.to_square, board.occupied)
        hits = attacks & loose
        if not hits or board.gives_check(move):
            continue
        board.push(move)
        try:
            queen = chess.BB_SQUARES[move.to_square]
            if board.is_attacked_by(defender, move.to_square) or board.is_repetition(3):
                continue
            board.push(chess.Move.null())
            try:
                mate = _queen_mates(board, queen)
            finally:
                board.pop()
            if not mate:
                continue
            # A defense that covers both threats makes the warning unnecessary.
            defenses = list(board.legal_moves)
            if not defenses:
                continue
            for defense in defenses:
                search.check_limits()
                board.push(defense)
                try:
                    if board.is_repetition(3):
                        break
                    # A piece interposing on the queen's line can itself be lost.
                    pieces = board.occupied_co[defender] & ~(board.pawns | board.kings)
                    wins_piece = any(
                        not board.is_attacked_by(defender, capture.to_square)
                        for capture in board.generate_legal_captures(from_mask=queen, to_mask=pieces)
                    )
                    if not wins_piece and not _queen_mates(board, queen):
                        break
                finally:
                    board.pop()
            else:
                return 180
        finally:
            board.pop()
    return 0


def _think(board, time_limit, max_depth=MAX_DEPTH, max_nodes=0):
    """Iterative deepening at the root. Always returns a legal move."""
    global LAST_INFO
    started = perf_counter()
    legal = list(board.legal_moves)
    if not legal:
        return chess.Move.null()
    if len(legal) == 1:
        LAST_INFO = {"iterations": [], "stats": {}, "nodes": 0, "only_move": True}
        return legal[0]

    base = len(board.move_stack)
    for table in HISTORY:
        table[:] = [value >> 1 for value in table]

    search = Search(started + TIME_FRACTION * time_limit, max_nodes)
    root_key = _key(board)
    entry = _probe(root_key) if USE_TT else None
    root_moves = legal
    search.order(board, root_moves, entry[4] if entry else None, 0)

    best_move = root_moves[0]
    best_score = 0
    prev_score = None
    iterations = []
    scores = {}
    probe_costs = {}
    shield = _castled_shield(board)
    loose_before = {sq for sq in chess.scan_forward(shield)
                    if board.is_attacked_by(not board.turn, sq)
                    and not board.is_attacked_by(board.turn, sq)}
    try:
        for depth in range(1, max_depth + 1):
            search.depth_limit = depth
            search.ext_limit = 2 * depth + 6
            alpha = -INF
            iter_best, iter_score = None, -INF
            for i, move in enumerate(root_moves):
                search.check_limits()
                if move not in probe_costs:
                    probe_costs[move] = (_opening_probe_cost(board, move)
                                         + _shield_cost(board, move, shield, loose_before)
                                         - _sniper_trade_bonus(board, move))
                    board.push(move)
                    try:
                        probe_costs[move] += _queen_double_threat(board, search)
                    finally:
                        board.pop()
                cost = probe_costs[move]
                raw_alpha = alpha + cost if abs(alpha) < MATE_BOUND else alpha
                board.push(move)
                if i == 0:
                    if USE_ASPIRATION and depth >= 4 and prev_score is not None \
                            and abs(prev_score) < MATE_BOUND:
                        low, high = prev_score + cost - ASPIRATION, prev_score + cost + ASPIRATION
                        score = -search.visit(board, depth - 1, -high, -low, 1)
                        if score <= low or score >= high:          # window missed: redo
                            score = -search.visit(board, depth - 1, -INF, INF, 1)
                    else:
                        score = -search.visit(board, depth - 1, -INF, INF, 1)
                else:
                    score = -search.visit(board, depth - 1, -raw_alpha - 1, -raw_alpha, 1)
                    if score > raw_alpha:
                        score = -search.visit(board, depth - 1, -INF, -raw_alpha, 1)
                board.pop()
                if abs(score) < MATE_BOUND:
                    score -= cost
                scores[move] = score
                if score > iter_score:
                    iter_score, iter_best = score, move
                    alpha = max(alpha, score)
                if score == MATE - 1:                              # mate in one: stop now
                    break
            # Reached only if the clock did not expire during this iteration.
            best_move, best_score, prev_score = iter_best, iter_score, iter_score
            iterations.append({
                "depth": depth, "score": iter_score, "move": iter_best.uci(),
                "nodes": search.nodes, "time": perf_counter() - started,
                "pv": [m.uci() for m in _pv_from_tt(board, iter_best)],
            })
            if iter_score == MATE - 1:
                break
            if iter_score > MATE_BOUND and depth >= MATE - iter_score:
                break                                              # proven forced mate
            root_moves.sort(key=lambda m: scores.get(m, -INF), reverse=True)
            root_moves.remove(iter_best)
            root_moves.insert(0, iter_best)
    except SearchExpired:
        if not iterations and iter_best is not None:
            best_move, best_score = iter_best, iter_score
    finally:
        while len(board.move_stack) > base:      # restore the live board exactly
            board.pop()

    LAST_INFO = {
        "iterations": iterations, "nodes": search.nodes, "score": best_score,
        "time": perf_counter() - started, "root_moves": [m.uci() for m in root_moves],
        "stats": {
            "qnodes": search.qnodes, "tt_hits": search.tt_hits, "tt_cuts": search.tt_cuts,
            "rfp": search.rfp, "futility": search.fut,
            "lmr": search.lmr, "lmr_re": search.lmr_re, "check_ext": search.ext,
            "killer_cuts": search.killer_cuts, "beta_cuts": search.beta_cuts,
            "first_move_cuts": search.first_move_cuts, "delta": search.delta,
        },
    }
    return best_move


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    """Return a legal move for a live position, leaving board and history intact."""
    return _think(board, time_limit)
