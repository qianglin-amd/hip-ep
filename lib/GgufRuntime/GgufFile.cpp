/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "GgufFile.h"

#include "hip/kquant_abi.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hipep::gguf {

namespace {

enum GgufValueType : uint32_t {
  kU8 = 0,
  kI8v = 1,
  kU16 = 2,
  kI16v = 3,
  kU32 = 4,
  kI32v = 5,
  kF32v = 6,
  kBool = 7,
  kString = 8,
  kArray = 9,
  kU64 = 10,
  kI64v = 11,
  kF64v = 12,
};

const TypeTraits kTraits[] = {
    /*  0 */ {"f32", 1, 4},
    /*  1 */ {"f16", 1, 2},
    /*  2 */ {"q4_0", 32, 18},
    /*  3 */ {"q4_1", 32, 20},
    /*  4 */ {nullptr, 0, 0},
    /*  5 */ {nullptr, 0, 0},
    /*  6 */ {"q5_0", 32, 22},
    /*  7 */ {"q5_1", 32, 24},
    /*  8 */ {"q8_0", 32, 34},
    /*  9 */ {"q8_1", 32, 36},
    /* 10 */ {"q2_K", 256, 84},
    /* 11 */ {"q3_K", 256, 110},
    /* 12 */ {"q4_K", 256, 144},
    /* 13 */ {"q5_K", 256, 176},
    /* 14 */ {"q6_K", 256, 210},
    /* 15 */ {"q8_K", 256, 292},
    /* 16 */ {"iq2_xxs", 256, 66},
    /* 17 */ {"iq2_xs", 256, 74},
    /* 18 */ {"iq3_xxs", 256, 98},
    /* 19 */ {"iq1_s", 256, 50},
    /* 20 */ {"iq4_nl", 32, 18},
    /* 21 */ {"iq3_s", 256, 110},
    /* 22 */ {"iq2_s", 256, 82},
    /* 23 */ {"iq4_xs", 256, 136},
    /* 24 */ {"i8", 1, 1},
    /* 25 */ {"i16", 1, 2},
    /* 26 */ {"i32", 1, 4},
    /* 27 */ {"i64", 1, 8},
    /* 28 */ {"f64", 1, 8},
    /* 29 */ {"iq1_m", 256, 56},
    /* 30 */ {"bf16", 1, 2},
};
const TypeTraits kMxfp4Traits = {"mxfp4", 32, 17};
// A row's bytes are those of its blocks.
const TypeTraits kQ8_0RowsTraits = {"q8_0 (rows first)", 32, 34};

} // namespace

const TypeTraits *typeTraits(uint32_t type) {
  if (type == kMXFP4)
    return &kMxfp4Traits;
  if (type == kQ8_0Rows)
    return &kQ8_0RowsTraits;
  if (type >= sizeof(kTraits) / sizeof(kTraits[0]) || !kTraits[type].name)
    return nullptr;
  return &kTraits[type];
}

int kquantFormat(uint32_t type) {
  switch (type) {
  case kQ4_K:
    return HIP_KQUANT_FORMAT_Q4_K;
  case kQ5_K:
    return HIP_KQUANT_FORMAT_Q5_K;
  case kQ6_K:
    return HIP_KQUANT_FORMAT_Q6_K;
  case kQ8_0:
    return HIP_KQUANT_FORMAT_Q8_0;
  case kQ4_0:
    return HIP_KQUANT_FORMAT_Q4_0;
  case kQ4_1:
    return HIP_KQUANT_FORMAT_Q4_1;
  case kQ5_0:
    return HIP_KQUANT_FORMAT_Q5_0;
  case kQ5_1:
    return HIP_KQUANT_FORMAT_Q5_1;
  case kIQ4_NL:
    return HIP_KQUANT_FORMAT_IQ4_NL;
  case kMXFP4:
    return HIP_KQUANT_FORMAT_MXFP4;
  case kQ2_K:
    return HIP_KQUANT_FORMAT_Q2_K;
  case kQ3_K:
    return HIP_KQUANT_FORMAT_Q3_K;
  case kIQ4_XS:
    return HIP_KQUANT_FORMAT_IQ4_XS;
  case kIQ2_XXS:
    return HIP_KQUANT_FORMAT_IQ2_XXS;
  case kIQ2_XS:
    return HIP_KQUANT_FORMAT_IQ2_XS;
  case kIQ2_S:
    return HIP_KQUANT_FORMAT_IQ2_S;
  case kIQ3_XXS:
    return HIP_KQUANT_FORMAT_IQ3_XXS;
  case kIQ3_S:
    return HIP_KQUANT_FORMAT_IQ3_S;
  case kIQ1_S:
    return HIP_KQUANT_FORMAT_IQ1_S;
  case kIQ1_M:
    return HIP_KQUANT_FORMAT_IQ1_M;
  default:
    return -1;
  }
}

class MappedFile {
public:
  explicit MappedFile(const std::string &path) {
#ifdef _WIN32
    file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                        OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (file_ == INVALID_HANDLE_VALUE)
      throw std::runtime_error("cannot open " + path);
    LARGE_INTEGER size;
    if (!GetFileSizeEx(file_, &size))
      throw std::runtime_error("cannot size " + path);
    size_ = static_cast<uint64_t>(size.QuadPart);
    mapping_ = CreateFileMappingA(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping_)
      throw std::runtime_error("cannot map " + path);
    data_ = static_cast<const uint8_t *>(
        MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
    if (!data_)
      throw std::runtime_error("cannot map a view of " + path);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0)
      throw std::runtime_error("cannot open " + path);
    struct stat st;
    if (fstat(fd_, &st) != 0)
      throw std::runtime_error("cannot size " + path);
    size_ = static_cast<uint64_t>(st.st_size);
    void *p = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (p == MAP_FAILED)
      throw std::runtime_error("cannot map " + path);
    data_ = static_cast<const uint8_t *>(p);
#endif
  }
  ~MappedFile() {
#ifdef _WIN32
    if (data_)
      UnmapViewOfFile(data_);
    if (mapping_)
      CloseHandle(mapping_);
    if (file_ != INVALID_HANDLE_VALUE)
      CloseHandle(file_);
#else
    if (data_)
      munmap(const_cast<uint8_t *>(data_), size_);
    if (fd_ >= 0)
      ::close(fd_);
#endif
  }
  const uint8_t *data() const { return data_; }
  uint64_t size() const { return size_; }

private:
#ifdef _WIN32
  HANDLE file_ = INVALID_HANDLE_VALUE;
  HANDLE mapping_ = nullptr;
#else
  int fd_ = -1;
#endif
  const uint8_t *data_ = nullptr;
  uint64_t size_ = 0;
};

namespace {

class Reader {
public:
  Reader(const uint8_t *data, uint64_t size) : data_(data), size_(size) {}
  template <typename T> T read() {
    need(sizeof(T));
    T value;
    std::memcpy(&value, data_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return value;
  }
  std::string readString() {
    const uint64_t n = read<uint64_t>();
    need(n);
    std::string s(reinterpret_cast<const char *>(data_ + pos_), n);
    pos_ += n;
    return s;
  }
  uint64_t pos() const { return pos_; }

private:
  void need(uint64_t n) const {
    if (pos_ + n > size_)
      throw std::runtime_error("GGUF file is truncated");
  }
  const uint8_t *data_;
  uint64_t size_;
  uint64_t pos_ = 0;
};

MetaValue readValue(Reader &r, uint32_t type) {
  MetaValue v;
  v.type = type;
  switch (type) {
  case kU8:
    v.u = r.read<uint8_t>();
    v.i = static_cast<int64_t>(v.u);
    break;
  case kI8v:
    v.i = r.read<int8_t>();
    v.u = static_cast<uint64_t>(v.i);
    break;
  case kU16:
    v.u = r.read<uint16_t>();
    v.i = static_cast<int64_t>(v.u);
    break;
  case kI16v:
    v.i = r.read<int16_t>();
    v.u = static_cast<uint64_t>(v.i);
    break;
  case kU32:
    v.u = r.read<uint32_t>();
    v.i = static_cast<int64_t>(v.u);
    break;
  case kI32v:
    v.i = r.read<int32_t>();
    v.u = static_cast<uint64_t>(v.i);
    break;
  case kU64:
    v.u = r.read<uint64_t>();
    v.i = static_cast<int64_t>(v.u);
    break;
  case kI64v:
    v.i = r.read<int64_t>();
    v.u = static_cast<uint64_t>(v.i);
    break;
  case kBool:
    v.i = r.read<uint8_t>() != 0;
    v.u = static_cast<uint64_t>(v.i);
    break;
  case kF32v:
    v.f = r.read<float>();
    break;
  case kF64v:
    v.f = r.read<double>();
    break;
  case kString:
    v.s = r.readString();
    break;
  case kArray: {
    v.arrayType = r.read<uint32_t>();
    const uint64_t n = r.read<uint64_t>();
    v.array.reserve(n);
    for (uint64_t k = 0; k < n; ++k)
      v.array.push_back(readValue(r, v.arrayType));
    break;
  }
  default:
    throw std::runtime_error("GGUF metadata has an unknown value type " +
                             std::to_string(type));
  }
  return v;
}

// "<prefix>-00001-of-00003.gguf" -> "<prefix>", 3; nothing for another name.
bool splitPrefix(const std::string &path, std::string &prefix, int &count) {
  const std::string tail = ".gguf";
  if (path.size() < tail.size() + 15)
    return false;
  const size_t end = path.size() - tail.size();
  // "-NNNNN-of-NNNNN" is 15 characters.
  const std::string part = path.substr(end - 15, 15);
  auto digits = [&](size_t at) {
    int v = 0;
    for (size_t i = at; i < at + 5; ++i) {
      if (part[i] < '0' || part[i] > '9')
        return -1;
      v = v * 10 + (part[i] - '0');
    }
    return v;
  };
  if (part[0] != '-' || part.compare(6, 4, "-of-") != 0 || digits(1) < 1)
    return false;
  count = digits(10);
  if (count < 1)
    return false;
  prefix = path.substr(0, end - 15);
  return true;
}

} // namespace

GgufFile::~GgufFile() = default;

std::unique_ptr<GgufFile> GgufFile::open(const std::string &path) {
  std::unique_ptr<GgufFile> file(new GgufFile());
  file->shards_.push_back({std::make_unique<MappedFile>(path), 0});
  file->parse(0, /*primary=*/true);

  const int64_t splitCount = file->getInt("split.count", 1);
  if (splitCount > 1) {
    std::string prefix;
    int count = 0;
    if (!splitPrefix(path, prefix, count) || count != splitCount)
      throw std::runtime_error(
          path + " is shard 1 of a split model, but its name does not say "
                 "where the other shards are");
    for (int i = 1; i < count; ++i) {
      char name[32];
      std::snprintf(name, sizeof(name), "-%05d-of-%05d.gguf", i + 1, count);
      file->shards_.push_back({std::make_unique<MappedFile>(prefix + name), 0});
      file->parse(i, /*primary=*/false);
    }
  }
  return file;
}

bool GgufFile::parse(int shardIndex, bool primary) {
  Shard &shard = shards_[shardIndex];
  Reader r(shard.file->data(), shard.file->size());
  if (r.read<uint32_t>() != 0x46554747u) // "GGUF"
    throw std::runtime_error("not a GGUF file");
  const uint32_t version = r.read<uint32_t>();
  if (version < 2)
    throw std::runtime_error("GGUF version " + std::to_string(version) +
                             " is not supported");
  const uint64_t tensorCount = r.read<uint64_t>();
  const uint64_t kvCount = r.read<uint64_t>();

  uint64_t alignment = 32;
  for (uint64_t i = 0; i < kvCount; ++i) {
    std::string key = r.readString();
    const uint32_t type = r.read<uint32_t>();
    MetaValue value = readValue(r, type);
    if (key == "general.alignment")
      alignment = value.u ? value.u : 32;
    if (primary || meta_.find(key) == meta_.end())
      meta_.emplace(std::move(key), std::move(value));
  }

  const size_t first = tensors_.size();
  for (uint64_t i = 0; i < tensorCount; ++i) {
    TensorInfo t;
    t.name = r.readString();
    t.nDims = static_cast<int>(r.read<uint32_t>());
    if (t.nDims < 1 || t.nDims > 4)
      throw std::runtime_error("tensor " + t.name + " has " +
                               std::to_string(t.nDims) + " dimensions");
    for (int d = 0; d < t.nDims; ++d)
      t.ne[d] = static_cast<int64_t>(r.read<uint64_t>());
    t.type = r.read<uint32_t>();
    t.offset = r.read<uint64_t>();
    t.shard = shardIndex;
    const TypeTraits *traits = typeTraits(t.type);
    if (!traits)
      throw std::runtime_error("tensor " + t.name + " has unknown type " +
                               std::to_string(t.type));
    const int64_t elements = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
    if (t.ne[0] % traits->blockElements != 0)
      throw std::runtime_error("tensor " + t.name +
                               " rows are not whole blocks");
    t.bytes = static_cast<uint64_t>(elements / traits->blockElements) *
              static_cast<uint64_t>(traits->blockBytes);
    tensorIndex_[t.name] = tensors_.size();
    tensors_.push_back(std::move(t));
  }
  shard.dataOffset = (r.pos() + alignment - 1) / alignment * alignment;
  for (size_t i = first; i < tensors_.size(); ++i) {
    const TensorInfo &t = tensors_[i];
    if (shard.dataOffset + t.offset + t.bytes > shard.file->size())
      throw std::runtime_error("tensor " + t.name +
                               " is past the end of its file");
  }
  return true;
}

const MetaValue *GgufFile::find(const std::string &key) const {
  auto it = meta_.find(key);
  return it == meta_.end() ? nullptr : &it->second;
}

int64_t GgufFile::getInt(const std::string &key, int64_t fallback) const {
  const MetaValue *v = find(key);
  return v ? v->i : fallback;
}

double GgufFile::getFloat(const std::string &key, double fallback) const {
  const MetaValue *v = find(key);
  if (!v)
    return fallback;
  if (v->type == kF32v || v->type == kF64v)
    return v->f;
  return static_cast<double>(v->i);
}

std::string GgufFile::getString(const std::string &key,
                                const std::string &fallback) const {
  const MetaValue *v = find(key);
  return v && v->type == kString ? v->s : fallback;
}

std::vector<int64_t> GgufFile::getIntArray(const std::string &key) const {
  std::vector<int64_t> out;
  if (const MetaValue *v = find(key)) {
    if (v->type == kArray) {
      for (const MetaValue &e : v->array)
        out.push_back(e.i);
    } else {
      out.push_back(v->i);
    }
  }
  return out;
}

std::vector<uint64_t> GgufFile::getUIntArray(const std::string &key) const {
  std::vector<uint64_t> out;
  if (const MetaValue *v = find(key)) {
    if (v->type == kArray) {
      for (const MetaValue &e : v->array)
        out.push_back(e.u);
    } else {
      out.push_back(v->u);
    }
  }
  return out;
}

const TensorInfo *GgufFile::tensor(const std::string &name) const {
  auto it = tensorIndex_.find(name);
  return it == tensorIndex_.end() ? nullptr : &tensors_[it->second];
}

const uint8_t *GgufFile::shardData(int i) const {
  return shards_[i].file->data() + shards_[i].dataOffset;
}

uint64_t GgufFile::shardDataBytes(int i) const {
  return shards_[i].file->size() - shards_[i].dataOffset;
}

} // namespace hipep::gguf
