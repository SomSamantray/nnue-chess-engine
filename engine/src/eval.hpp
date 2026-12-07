#pragma once

#include "nnue.hpp"
#include "position.hpp"

namespace nnue_chess {

// PeSTO-style tapered handcrafted evaluation used as fallback when no .nnue file is loaded.
int evaluate_hce(const Position& pos);

inline int evaluate(const Position& pos, const NNUENetwork& net, const NNUEStack& stack) {
    if (net.is_loaded()) {
        return stack.evaluate(net, pos.side_to_move());
    }
    return evaluate_hce(pos);
}

}  // namespace nnue_chess
