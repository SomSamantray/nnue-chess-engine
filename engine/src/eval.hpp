#pragma once

#include "nnue.hpp"
#include "position.hpp"

#include <algorithm>

namespace nnue_chess {

// PeSTO-style tapered handcrafted evaluation used as fallback when no .nnue file is loaded.
int evaluate_hce(const Position& pos);

inline int evaluate(const Position& pos, const NNUENetwork& net, const NNUEStack& stack) {
    int raw = net.is_loaded() ? stack.evaluate(net, pos.side_to_move()) : evaluate_hce(pos);
    return std::clamp(raw, -MATE_IN_MAX_PLY + 1, MATE_IN_MAX_PLY - 1);
}

}  // namespace nnue_chess
