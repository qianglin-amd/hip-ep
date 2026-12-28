/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// A GGUF model as files on disk: its metadata, its tensors and where each
// tensor's bytes are, over every shard of a split model (llama.cpp's
// "-0000i-of-0000n.gguf" names). The files are memory-mapped; nothing is
// copied until the caller uploads a shard's data.

#ifndef HIPEP_GGUF_GGUFFILE_H
#define HIPEP_GGUF_GGUFFILE_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace hipep::gguf {

// GGML's type numbers, as GGUF stores them.
enum GgmlType : uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ4_0 = 2,
  kQ4_1 = 3,
  kQ5_0 = 6,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ8_1 = 9,
  kQ2_K = 10,
  kQ3_K = 11,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kQ8_K = 15,
  kIQ2_XXS = 16,
  kIQ2_XS = 17,
  kIQ3_XXS = 18,
  kIQ1_S = 19,
  kIQ4_NL = 20,
  kIQ3_S = 21,
  kIQ2_S = 22,
  kIQ4_XS = 23,
  kI8 = 24,
  kI16 = 25,
  kI32 = 26,
  kI64 = 27,
  kF64 = 28,
  kIQ1_M = 29,
  kBF16 = 30,
  kMXFP4 = 39,
  // Not a type of GGML's: Q8_0 whose every row holds its values ahead of its
  // scales (Qwen4Model's rowsFirst). No kernel of the kquant library reads
  // it.
  kQ8_0Rows = 0x1008,
};

struct TypeTraits {
  const char *name;
  int64_t blockElements;
  int64_t blockBytes;
};

// Null for a type this runtime does not know.
const TypeTraits *typeTraits(uint32_t type);

// The custom kernels' HIP_KQUANT_FORMAT_* of a packed block type, or -1.
int kquantFormat(uint32_t type);

struct MetaValue {
  uint32_t type = 0; // GGUF value type
  int64_t i = 0;     // signed integers and bools
  uint64_t u = 0;    // unsigned integers
  double f = 0.0;
  std::string s;
  uint32_t arrayType = 0;
  std::vector<MetaValue> array;
};

struct TensorInfo {
  std::string name;
  uint32_t type = 0;
  int nDims = 0;
  int64_t ne[4] = {1, 1, 1, 1};
  uint64_t offset = 0; // within its shard's data section
  uint64_t bytes = 0;
  int shard = 0;
};

class MappedFile;

class GgufFile {
public:
  // Opens `path` and, for a split model, the other shards beside it.
  static std::unique_ptr<GgufFile> open(const std::string &path);
  ~GgufFile();

  const MetaValue *find(const std::string &key) const;
  int64_t getInt(const std::string &key, int64_t fallback) const;
  double getFloat(const std::string &key, double fallback) const;
  std::string getString(const std::string &key,
                        const std::string &fallback) const;
  // Integer or bool array elements (signed or unsigned), empty when absent.
  std::vector<int64_t> getIntArray(const std::string &key) const;
  std::vector<uint64_t> getUIntArray(const std::string &key) const;

  const TensorInfo *tensor(const std::string &name) const;
  const std::vector<TensorInfo> &tensors() const { return tensors_; }

  int shardCount() const { return static_cast<int>(shards_.size()); }
  // The bytes of shard `i`'s data section, mapped.
  const uint8_t *shardData(int i) const;
  uint64_t shardDataBytes(int i) const;

private:
  GgufFile() = default;
  struct Shard {
    std::unique_ptr<MappedFile> file;
    uint64_t dataOffset = 0;
  };
  bool parse(int shardIndex, bool primary);

  std::vector<Shard> shards_;
  std::map<std::string, MetaValue> meta_;
  std::vector<TensorInfo> tensors_;
  std::map<std::string, size_t> tensorIndex_;
};

} // namespace hipep::gguf

#endif // HIPEP_GGUF_GGUFFILE_H
