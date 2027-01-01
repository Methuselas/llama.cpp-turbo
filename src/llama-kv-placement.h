#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

// Decides for each K and V tensor of one context if it stays in device memory or goes to device-mapped host memory.
// All KV caches of the context share one instance. Sizes are in bytes.
struct llama_kv_placement {
    struct layer {
        bool k_mapped = false;
        bool v_mapped = false;
    };

    // throws on settings that cannot work or that would have no effect
    void init(size_t device_limit, size_t mapped_limit, size_t staging_size, bool offload) {
        if (staging_size > 0 && (!offload || device_limit == 0)) {
            throw std::runtime_error("kv_staging_size needs a KV cache offload with kv_device_limit");
        }
        if (staging_size > device_limit) {
            throw std::runtime_error("kv_staging_size is part of kv_device_limit and must not exceed it");
        }
        if (mapped_limit > 0 && device_limit == 0) {
            throw std::runtime_error("kv_mapped_limit needs kv_device_limit");
        }
        if (device_limit > 0 && !offload) {
            throw std::runtime_error("kv_device_limit needs a KV cache offload");
        }

        device_limit_ = device_limit;
        mapped_limit_ = mapped_limit;
        staging_requested_ = staging_size;
        reset(true);
    }

    // call before the memory of the context is created
    // without staging (no flash attention) the whole device limit is for K/V
    void reset(bool can_stage) {
        staging_ = can_stage ? staging_requested_ : 0;
        device_used_.clear();
        mapped_devices_.clear();
        device_total_ = 0;
        mapped_total_ = 0;
        mapped_layer_max_ = 0;
    }

    // place K, then V of one layer; size_v = 0 if the layer has no V
    // throws if the host memory limit does not allow it
    layer place_layer(ggml_backend_dev_t dev, size_t size_k, size_t size_v) {
        layer res;
        size_t mapped = 0;

        res.k_mapped = place(dev, size_k, mapped);
        res.v_mapped = size_v > 0 && place(dev, size_v, mapped);

        mapped_layer_max_ = std::max(mapped_layer_max_, mapped);

        return res;
    }

    size_t device_limit() const { return device_limit_; } // per device, 0 = no limit

    size_t staging_requested() const { return staging_requested_; }
    size_t staging_size() const { return staging_; } // per device, part of the device limit

    size_t device_total()     const { return device_total_; }     // K/V in device memory, all devices
    size_t mapped_total()     const { return mapped_total_; }     // K/V in host memory, all devices
    size_t mapped_layer_max() const { return mapped_layer_max_; } // largest K + V of one layer in host memory

    bool has_mapped(ggml_backend_dev_t dev) const { return mapped_devices_.count(dev) > 0; }

private:
    // returns true if the tensor goes to host memory
    bool place(ggml_backend_dev_t dev, size_t size, size_t & mapped) {
        size_t & used = device_used_[dev];
        if (used + size + staging_ <= device_limit_) {
            used += size;
            device_total_ += size;
            return false;
        }

        if (mapped_limit_ > 0 && mapped_total_ + size > mapped_limit_) {
            throw std::runtime_error("kv_mapped_limit: the KV cache needs more than " +
                    std::to_string(mapped_limit_ / (1024*1024)) + " MiB of host memory");
        }
        mapped_devices_.insert(dev);
        mapped_total_ += size;
        mapped += size;

        return true;
    }

    size_t device_limit_      = 0;
    size_t mapped_limit_      = 0; // 0 = no limit
    size_t staging_requested_ = 0;
    size_t staging_           = 0;

    std::map<ggml_backend_dev_t, size_t> device_used_;
    std::set<ggml_backend_dev_t>         mapped_devices_;

    size_t device_total_     = 0;
    size_t mapped_total_     = 0;
    size_t mapped_layer_max_ = 0;
};
