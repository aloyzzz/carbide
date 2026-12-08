#pragma once

#include "carbide/types.hpp"

#include <cstdint>
#include <functional>

#ifdef CARBIDE_USE_SYCL
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#endif

namespace carbide {

// ============================================================================
// Level Zero Immediate Command List / SYCL Graph Capture (Section 7.1 & 3.1)
// Records the entire M=1 decode step (all layers) into a reusable executable
// graph so steady-state decode replays with ONE host submission per token,
// eliminating the +1,000 kernel dispatch/token overhead on Arc Pro B60.
// ============================================================================
struct MutableDecodeArgs {
    int32_t token_id          = 0;
    int32_t seq_pos           = 0;
    int32_t kv_block_offset   = 0;
    int32_t spec_state_slot   = 0;
};

class DecodeGraphCapture {
public:
    DecodeGraphCapture() = default;

    bool is_captured() const { return captured_; }

    // Updates device-resident mutable scalar parameters without re-recording the graph
    void update_args(const MutableDecodeArgs& args) {
        current_args_ = args;
#ifdef CARBIDE_USE_SYCL
        if (queue_ && dev_args_) {
            queue_->memcpy(dev_args_, &current_args_, sizeof(MutableDecodeArgs)).wait();
        }
#endif
    }

    const MutableDecodeArgs& args() const { return current_args_; }
    const MutableDecodeArgs* device_args_ptr() const { return dev_args_ ? dev_args_ : &current_args_; }

#ifdef CARBIDE_USE_SYCL
    void init_sycl(sycl::queue& q) {
        queue_ = &q;
        dev_args_ = sycl::malloc_device<MutableDecodeArgs>(1, q);
    }

    // Captures `decode_body()` into a SYCL / Level Zero mutable command graph
    void capture(const std::function<void()>& decode_body) {
        namespace sycl_exp = sycl::ext::oneapi::experimental;
        if (!queue_) {
            decode_body();
            return;
        }
        sycl_exp::command_graph<sycl_exp::graph_state::modifiable> graph(
            queue_->get_context(), queue_->get_device());
        graph.begin_recording(*queue_);
        decode_body();
        graph.end_recording(*queue_);
        exec_graph_ = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::executable>>(
            graph.finalize());
        captured_ = true;
    }

    void replay() {
        if (captured_ && queue_ && exec_graph_) {
            queue_->ext_oneapi_graph(*exec_graph_).wait();
        }
    }

    ~DecodeGraphCapture() {
        if (queue_ && dev_args_) {
            sycl::free(dev_args_, *queue_);
        }
    }
#else
    void capture(const std::function<void()>& decode_body) {
        recorded_fn_ = decode_body;
        captured_ = true;
    }

    void replay() {
        if (captured_ && recorded_fn_) {
            recorded_fn_();
        }
    }
#endif

private:
    bool captured_ = false;
    MutableDecodeArgs current_args_{};
    MutableDecodeArgs* dev_args_ = nullptr;
#ifdef CARBIDE_USE_SYCL
    sycl::queue* queue_ = nullptr;
    std::unique_ptr<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> exec_graph_;
#else
    std::function<void()> recorded_fn_;
#endif
};

} // namespace carbide
