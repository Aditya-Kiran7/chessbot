# Team name: Mittens

**Members:** Aditya Kiran Parasa, 25B0743

## Our approach

The arena calls get_move(board, time_limit). The bot searches legal moves on the supplied python-chess board and restores the position and move history before returning its choice.
One turn
1. Save a legal fallback. Search one half-move deep, then two, then three, keeping the winner from each completed depth. The search targets 84% of the clock, about 210 ms in the qualifier. If interrupted during its first pass, it uses the best fully examined candidate so far.
2. Use negamax with alpha-beta pruning. Principal variation search examines the first candidate with a full score window. Later candidates receive a cheaper test and a full-depth or wider search when their score warrants it. Promotions, valuable captures and successful quiet moves are searched early.
3. At the horizon, continue captures and all four promotion choices. While in check, consider legal escapes. Stop after ten extra half-moves or at the overall ply cap. The bot checks terminal outcomes before static evaluation, including stalemate and actual threefold repetition. Checking captures and promotions are exempt from delta pruning.
4. Evaluate material and piece placement, pawn structure, rook files, mobility, and king safety. In simplified positions the king becomes more active. Draws score zero. A quicker forced mate scores higher.
5. Reuse move-order hints in a fixed table of 32,768 slots. A cached score can cut off a search only when the stored and current positions both have a zero half-move clock, match in game length, and meet the search depth and bound requirements. Reversible positions still benefit from move ordering. The bot searches actual moves throughout.
The main search uses check extensions, late-move reductions and shallow futility pruning. These trade some search accuracy for time. The static weights are hand-written. The bot uses only python-chess and the standard library.

