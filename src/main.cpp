#include "carbide/engine.hpp"
#include "carbide/gguf.hpp"
#include "carbide/repacker.hpp"

#include <chrono>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage() {
    std::cout
        << "Carbide — Qwen Inference Engine for Intel Arc Pro B60 (Xe2 / BMG-G21)\n"
        << "Tuned for lossless GGUF Q4_K_M & Q4_K_L zero-shuffle VNNI-2/VNNI-4 execution.\n\n"
        << "Usage:\n"
        << "  carbide --selftest\n"
        << "  carbide --inspect-gguf <model.gguf>\n"
        << "  carbide --repack <in.gguf> <out.b60w4>\n"
        << "  carbide --benchmark [--profile q4_k_m|q4_k_l] [--arch qwen2.5|qwen3|qwen3moe|qwen4]\n"
        << "  carbide --run <model.b60w4> [--max-tokens N]\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }

    std::string cmd = argv[1];

    if (cmd == "--selftest") {
        carbide::ExecContext ctx;
        auto rep = carbide::run_startup_selftest(ctx);
        std::cout << rep.summary();
        return rep.all_passed ? 0 : 1;
    }

    if (cmd == "--inspect-gguf" && argc >= 3) {
        carbide::GGUFFile gguf;
        std::string err;
        if (!gguf.open(argv[2], err)) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        std::cout << gguf.summary();
        return 0;
    }

    if (cmd == "--repack" && argc >= 4) {
        std::string err;
        auto t0 = std::chrono::steady_clock::now();
        if (!carbide::convert_gguf_to_b60w4(argv[2], argv[3], err)) {
            std::cerr << "Repack error: " << err << "\n";
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "Successfully repacked " << argv[2] << " -> " << argv[3]
                  << " (" << ms << " ms)\n";
        return 0;
    }

    if (cmd == "--benchmark") {
        carbide::QuantProfile prof = carbide::QuantProfile::Q4_K_L;
        carbide::QwenArch arch     = carbide::QwenArch::QWEN3_DENSE;

        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--profile" && i + 1 < argc) {
                std::string p = argv[++i];
                if (p == "q4_k_m") prof = carbide::QuantProfile::Q4_K_M;
                else if (p == "q4_k_l") prof = carbide::QuantProfile::Q4_K_L;
                else if (p == "g128") prof = carbide::QuantProfile::AUTOROUND_W4_G128;
            } else if (arg == "--arch" && i + 1 < argc) {
                std::string a = argv[++i];
                if (a == "qwen2.5") arch = carbide::QwenArch::QWEN2_5_DENSE;
                else if (a == "qwen3") arch = carbide::QwenArch::QWEN3_DENSE;
                else if (a == "qwen3moe") arch = carbide::QwenArch::QWEN3_MOE;
                else if (a == "qwen4") arch = carbide::QwenArch::QWEN4_HYBRID;
            }
        }

        // Always run startup self-test first (Blueprint Section 7.3)
        carbide::ExecContext ctx;
        auto selftest = carbide::run_startup_selftest(ctx);
        std::cout << selftest.summary();
        if (!selftest.all_passed) return 1;

        auto cfg = carbide::QwenModelConfig::preset_tiny_test(arch, prof);
        carbide::QwenEngine engine;
        engine.init_synthetic(cfg);
        std::cout << "\n" << engine.vram_and_roofline_report() << "\n";

        std::vector<int32_t> prompt = {1, 42, 17, 99, 128, 7, 55, 200};
        auto t0 = std::chrono::steady_clock::now();
        auto out = engine.generate(prompt, 8, carbide::SamplingConfig::qwen_non_thinking());
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << "Generated " << (out.size() - prompt.size()) << " tokens in " << ms << " ms: [";
        for (size_t i = prompt.size(); i < out.size(); ++i) {
            std::cout << out[i] << (i + 1 < out.size() ? ", " : "");
        }
        std::cout << "]\n";
        return 0;
    }

    if (cmd == "--run" && argc >= 3) {
        int max_tokens = 16;
        for (int i = 3; i < argc; ++i) {
            if (std::string(argv[i]) == "--max-tokens" && i + 1 < argc) {
                max_tokens = std::stoi(argv[++i]);
            }
        }
        carbide::QwenEngine engine;
        std::string err;
        if (!engine.init_from_b60w4(argv[2], err)) {
            std::cerr << "Load error: " << err << "\n";
            return 1;
        }
        std::cout << engine.vram_and_roofline_report() << "\n";
        auto out = engine.generate({1, 2, 3, 4}, max_tokens, carbide::SamplingConfig::qwen_non_thinking());
        std::cout << "Output token IDs: ";
        for (int32_t t : out) std::cout << t << " ";
        std::cout << "\n";
        return 0;
    }

    print_usage();
    return 1;
}
