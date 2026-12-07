#include "uci.hpp"

#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    nnue_chess::UCIEngine engine;
    // Optional CLI convenience: `--evalfile <path>` preloads an NNUE weight file.
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--evalfile") {
            std::string err;
            if (!engine.network().load_from_file(argv[i + 1], &err)) {
                std::cerr << "Warning: failed to load NNUE file: " << err << "\n";
            }
        }
    }
    engine.loop(std::cin, std::cout);
    return 0;
}
