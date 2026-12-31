// src/models/museglimmer/drafter_load.cpp - the drafter's weights to the main card (drafter.hpp): its NVFP4 projections as
// the release stores them and any STQ_PAIR1 projections in one slab (or EXL3 mul1 blobs in the exl3 section), the
// convolutions' kernel projections and selector hidden projection BF16 or STQ_PAIR1, the selector codebooks BF16 as
// stored (an EXL3 drafter's in mapped pinned host RAM, as Ember keeps them, with its projections too when the card has no
// room for them: place_exl3_drafter; an NVFP4 drafter's there only on a tight card), and the norms' and base kernels'
// BF16 values as fp32 (exact).
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cstring>

namespace basalt::models::museglimmer {
float* MuseGlimmerModel::f32_of_bf16(const std::string& name, int64_t n, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) n * 2) {
        err = name + (t ? " is not BF16 of " + std::to_string(n) + " values" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) n);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        std::memcpy(&f[(size_t) i], &u, 4);
    }
    float* p = (float*) device_buf((uint64_t) n * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

const uint16_t* MuseGlimmerModel::bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                                 std::string& err, bool host) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return nullptr;
    }
    if (host) {   // mapped pinned host RAM; the kernels read its device alias (matrix_data counts it in host_embedding_bytes_)
        const uint8_t* m = matrix_data(*t, reads, file, true, err);
        if (m) host_draft_bytes_ += t->bytes;
        return reinterpret_cast<const uint16_t*>(m);
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<const uint16_t*>(p);
}

const uint16_t* MuseGlimmerModel::bf16_as_stored_pinned(const std::string& name, int64_t rows, int64_t cols, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return nullptr;
    }
    void* dp = nullptr;
    void* hp = host_mapped_buf(t->bytes, dp);
    if (!hp) return nullptr;
    if (!platform::pread_all(fd_, hp, t->bytes, t->offset)) {
        host_bufs_.pop_back();
        cudaFreeHost(hp);
        err = "cannot read " + name;
        return nullptr;
    }
    host_selector_bytes_ += t->bytes;
    basalt::log::info("basalt museglimmer", "%s: %.1f MiB mapped in pinned host RAM",
                      name.c_str(), (double) t->bytes / (double) (1ull << 20));
    return static_cast<const uint16_t*>(dp);
}

bool MuseGlimmerModel::stq_tensor_into_dev(const std::string& tensor_name, int64_t rows, int64_t K, core::LoadPlan& reads,
                                           int file, void* dev_dst, uint64_t dst_cap, StqMat& stq, std::string& err) {
    const TensorRef* t = pack_.find(tensor_name);
    int rate_n = 0;
    if (!t || !stq_pair_type(t->type, rate_n) || t->section != "stq" || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
        t->bytes != stq_pair_blob_bytes(rows, K, rate_n) || t->bytes > dst_cap) {
        err = tensor_name + ": malformed STQ_PAIR1 tensor";
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = dev_dst;
    it.device = load_dev_;
    reads.add(it);
    stq.blob = static_cast<const uint8_t*>(dev_dst);
    stq.rows = rows;
    stq.K = K;
    stq.rate_n = rate_n;
    stq.window = basalt::kernels::cpu::stq_pair_window(t->type);
    stq.bytes = t->bytes;
    weight_bytes_ += t->bytes;
    return true;
}

bool MuseGlimmerModel::bf16_or_stq(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                   uint8_t* slab_base, const DraftSlab* slab, const uint16_t*& bf16, StqMat& stq,
                                   std::string& err, bool host) {
    const TensorRef* t = pack_.find(name);
    int rate_n = 0;
    if (t && stq_pair_type(t->type, rate_n)) {   // STQ_PAIR1 stays on the card (an EXL3 drafter has none)
        if (slab && slab_base) {
            auto it = slab->offsets.find(name);
            if (it != slab->offsets.end() && it->second <= slab->slab_bytes)
                return stq_tensor_into_dev(name, rows, cols, reads, file, slab_base + it->second,
                                           slab->slab_bytes - it->second, stq, err);
        }
        void* p = device_buf(t->bytes);
        if (!p) {
            err = "out of device memory loading " + name;
            return false;
        }
        return stq_tensor_into_dev(name, rows, cols, reads, file, p, t->bytes, stq, err);
    }
    bf16 = bf16_as_stored(name, rows, cols, reads, file, err, host);
    return bf16 != nullptr;
}

bool MuseGlimmerModel::load_drafter(core::LoadPlan& reads, int file, std::string& err, bool map_selectors_host) {
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    auto w = std::make_unique<DraftWeights>();
    w->g = d;
    const uint64_t before = weight_bytes_;
    DraftSlab slab;
    uint8_t* slab_base = nullptr;
    const bool has_slab = make_draft_slab(pack_, slab);
    if (has_slab) {
        slab_base = static_cast<uint8_t*>(device_buf(slab.slab_bytes));
        if (!slab_base) {
            err = "out of device memory loading drafter slab";
            return false;
        }
    }
    const auto load_proj = [&](const std::string& name, int64_t rows, int64_t K, Mat& nv, StqMat& stq) -> bool {
        const std::string tname = name + ".weight";
        const TensorRef* t = pack_.find(tname);
        int rate_n = 0;
        if (t && stq_pair_type(t->type, rate_n)) w->has_stq = true;
        else w->has_nvfp4 = true;
        const auto it = slab.offsets.find(tname);
        if (has_slab && it != slab.offsets.end())
            return proj_mat_into_dev(name, rows, K, reads, file, slab_base + it->second, slab.slab_bytes - it->second,
                                     nv, stq, err);
        return proj_mat(name, rows, K, reads, file, nv, stq, err);
    };
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    const auto load_selector = [&](const std::string& name, int64_t rows, int64_t cols) -> const uint16_t* {
        if (map_selectors_host) {
            std::string pin_err;
            if (const uint16_t* p = bf16_as_stored_pinned(name, rows, cols, pin_err)) return p;
            basalt::log::warn("basalt museglimmer", "could not map %s in pinned host RAM (%s); keeping it on device",
                              name.c_str(), pin_err.empty() ? "cudaHostAlloc failed" : pin_err.c_str());
        }
        return bf16_as_stored(name, rows, cols, reads, file, err);
    };
    // an EXL3 drafter's projections are mul1 blobs in the exl3 section; the NVFP4 drafter's are planes
    const TensorRef* fc0 = pack_.find("dflash.fc.0.weight");
    int k2 = 0;
    w->exl3 = fc0 && exl3_type(fc0->type, k2);
    // An EXL3 drafter's matrices go on the card when place_exl3_drafter found room (pack_.exl3_drafter_card), else to mapped
    // pinned host RAM (drafter_tensor_on_host), which the window reads over PCIe several times. Norms, bases, rings: card.
    const bool host = w->exl3 && !pack_.exl3_drafter_card;
    const uint64_t pinned_before = host_embedding_bytes_;
    const auto ex = [&](const std::string& name, int64_t rows, int64_t K, Exl3Mat& m) {
        return exl3_mat(name, rows, K, reads, file, m, err, host);
    };
    for (int j = 0; j < kTaps; ++j)
        if (w->exl3 ? !ex("dflash.fc." + std::to_string(j), E, E, w->fc_exl3[j])
                    : !load_proj("dflash.fc." + std::to_string(j), E, E, w->fc[j], w->stq_fc[j]))
            return false;
    if (!(w->hidden_norm = f32_of_bf16("dflash.hidden_norm.weight", E, err)) || !(w->norm = f32_of_bf16("dflash.norm.weight", E, err)) ||
        !bf16_or_stq("dflash.selector.hidden.weight", d.rank, E, reads, file, slab_base, has_slab ? &slab : nullptr,
                     w->sel_h, w->stq_sel_h, err, host) ||
        // an EXL3 drafter's codebooks go to mapped host RAM like Ember's (drafter_host_codebook_bytes): rows gathered per draft
        !(w->pred = w->exl3 ? bf16_as_stored("dflash.selector.pred", g.n_vocab, d.rank, reads, file, err, true)
                            : load_selector("dflash.selector.pred", g.n_vocab, d.rank)) ||
        !(w->succ = w->exl3 ? bf16_as_stored("dflash.selector.succ", g.n_vocab, d.rank, reads, file, err, true)
                            : load_selector("dflash.selector.succ", g.n_vocab, d.rank)))
        return false;
    if (w->stq_sel_h.blob) w->has_stq = true;
    w->layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        if (w->exl3 ? (!ex(b + "attn_q", qd, E, L.exl3_q) || !ex(b + "attn_k", kd, E, L.exl3_k) ||
                       !ex(b + "attn_v", kd, E, L.exl3_v) || !ex(b + "attn_output", E, qd, L.exl3_o) ||
                       !ex(b + "ffn_gate", d.n_ff, E, L.exl3_gate) || !ex(b + "ffn_up", d.n_ff, E, L.exl3_up) ||
                       !ex(b + "ffn_down", E, d.n_ff, L.exl3_down))
                    : (!load_proj(b + "attn_q", qd, E, L.q, L.stq_q) || !load_proj(b + "attn_k", kd, E, L.k, L.stq_k) ||
                       !load_proj(b + "attn_v", kd, E, L.v, L.stq_v) || !load_proj(b + "attn_output", E, qd, L.o, L.stq_o) ||
                       !load_proj(b + "ffn_gate", d.n_ff, E, L.gate, L.stq_gate) ||
                       !load_proj(b + "ffn_up", d.n_ff, E, L.up, L.stq_up) ||
                       !load_proj(b + "ffn_down", E, d.n_ff, L.down, L.stq_down)))
            return false;
        if ((L.stq_gate.blob != nullptr) != (L.stq_up.blob != nullptr)) {
            err = b + "ffn: mixed STQ_PAIR1 and NVFP4 between gate and up is not supported";
            return false;
        }
        if (!bf16_or_stq(b + "attn_conv.weight", dyn, E, reads, file, slab_base, has_slab ? &slab : nullptr,
                         L.conv_a, L.stq_conv_a, err, host) ||
            !bf16_or_stq(b + "ffn_conv.weight", dyn, E, reads, file, slab_base, has_slab ? &slab : nullptr,
                         L.conv_f, L.stq_conv_f, err, host) ||
            !(L.attn_norm = f32_of_bf16(b + "attn_norm.weight", E, err)) || !(L.ffn_norm = f32_of_bf16(b + "post_attention_norm.weight", E, err)) ||
            !(L.q_norm = f32_of_bf16(b + "attn_q_norm.weight", d.hd, err)) || !(L.k_norm = f32_of_bf16(b + "attn_k_norm.weight", d.hd, err)) ||
            !(L.base_a = f32_of_bf16(b + "attn_conv.base", 4 * E, err)) || !(L.base_f = f32_of_bf16(b + "ffn_conv.base", 4 * E, err)))
            return false;
        if (L.stq_conv_a.blob || L.stq_conv_f.blob) w->has_stq = true;
    }
    w->bytes = weight_bytes_ - before;
    // all this drafter mapped (matrix_data counts every mapped tensor in host_embedding_bytes_), codebooks included
    host_draft_bytes_ = host_embedding_bytes_ - pinned_before;
    if (w->exl3) {
        basalt::log::info("basalt museglimmer", "drafter: DFlash 2 EXL3, %d layers, blocks of %d, %.2f GiB on the card + %.2f GiB in mapped pinned RAM (%s)",
                          d.layers, d.block, (double) w->bytes / (double) (1ull << 30), (double) host_draft_bytes_ / (double) (1ull << 30),
                          host ? "projections and codebooks" : "codebooks");
    } else if (w->has_stq) {
        basalt::log::info("basalt museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card (%s)",
                          d.layers, d.block, (double) w->bytes / (double) (1ull << 30),
                          w->has_nvfp4 ? "STQ_PAIR1 + NVFP4" : "STQ_PAIR1");
    } else {
        basalt::log::info("basalt museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card as the release stores it",
                          d.layers, d.block, (double) w->bytes / (double) (1ull << 30));
    }
    draft_ = std::move(w);
    return true;
}

}  // namespace basalt::models::museglimmer
