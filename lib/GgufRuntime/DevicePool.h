/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Blocks of device memory of one size, each held by as many owners as want
// it. A block goes back to the pool when its last owner lets go of it, and is
// handed out again before the pool allocates another.

#ifndef HIPEP_GGUF_DEVICEPOOL_H
#define HIPEP_GGUF_DEVICEPOOL_H

#include <cstdint>
#include <memory>

namespace hipep::gguf {

class DevicePool {
public:
  using Block = std::shared_ptr<void>;

  explicit DevicePool(uint64_t bytes);

  // A block no one holds, null where the device has no memory for one. What
  // it held is still in it. A stream may have work queued on the block from
  // its last owner: the new one's work goes on that stream, after it.
  Block take();
  // Frees the blocks no one holds.
  void trim();

  uint64_t bytes() const;    // of a block
  int64_t allocated() const; // blocks, held or not
  int64_t spare() const;     // blocks no one holds

private:
  // Outlives the pool while a block does.
  struct State;
  std::shared_ptr<State> state_;
};

} // namespace hipep::gguf

#endif // HIPEP_GGUF_DEVICEPOOL_H
