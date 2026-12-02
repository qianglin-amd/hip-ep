/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "LlvmIrJit.h"

// HIP host API must precede the LLVM ORC headers: an ORC header pulls in
// <intrin.h> on MSVC, which otherwise breaks HIP's vector-type headers.
#ifdef HIPDNN_EP_LINK_HIP_HOST
#include <hip/hip_runtime_api.h>
#endif

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/ADT/StringSwitch.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/ExecutionEngine/JITLink/JITLinkMemoryManager.h>
#include <llvm/ExecutionEngine/JITSymbol.h>
#include <llvm/ExecutionEngine/ObjectCache.h>
#include <llvm/ExecutionEngine/Orc/AbsoluteSymbols.h>
#include <llvm/ExecutionEngine/Orc/CompileUtils.h>
#include <llvm/ExecutionEngine/Orc/ExecutionUtils.h>
#include <llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/ExecutionEngine/SectionMemoryManager.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/Path.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Support/xxhash.h>
#include <llvm/TargetParser/Triple.h>

// Plugin-registry accessors (pluginBitcodeBuffers / pluginLibraries /
// pluginLibraryPaths). Provided by LibHipCompiler, which every host linking
// this lib also links (see this dir's CMakeLists).
#include "hip/Compiler/PluginRegistry.h"
#include "hip/env.h" // shared cross-platform env reader (single Win32 call)

#include <glog/logging.h>

// Per-OS runtime bitcode embedded as bytes; emitted by
// backend-mlir-compiler/custom-op-mlir/CMakeLists.txt from runtime.bc.
extern "C" const unsigned char runtime_bc_data[];
extern "C" const std::size_t runtime_bc_data_size;

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <new>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace mlir_compilation::customop {

namespace {

void ensureLLVMNativeTargetInitialized() {
  static std::once_flag once;
  std::call_once(once, []() {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
  });
}

// Build the LLJITBuilder for this host.
//
// On Windows this replaces LLJIT's default object linking layer with one whose
// memory manager reserves a single contiguous allocation per object. Without
// it, JITting a model kills the host process at random with
//
//   LLVM ERROR: IMAGE_REL_AMD64_ADDR32NB relocation requires an ordered
//               section layout
//
// Why: LLJIT picks the linker by triple (LLJITBuilderState::
// prepareForConstruction); for x86_64 the rule is
// `UseJITLink = !TT.isOSBinFormatCOFF()`, so Linux/ELF gets JITLink and
// Windows/COFF gets RuntimeDyld. MSVC-style x86_64 COFF always carries
// .pdata/.xdata SEH unwind tables whose entries are image-relative, fixed up
// with IMAGE_REL_AMD64_ADDR32NB. RuntimeDyldCOFFX86_64 resolves those against a
// *faked* __ImageBase -- the lowest section load address, cached on first use
// -- and calls report_fatal_error whenever a target lands below that base or
// more than 4 GB above it. Its own comment says the memory manager is expected
// to guarantee CodeSection < ReadOnlySection < ReadWriteSection.
//
// LLJIT's default manager is `SectionMemoryManager()`, which does not: it
// serves code / rodata / rwdata from independent VirtualAlloc slabs and
// promises neither ordering nor proximity. Whether a process survives is down
// to where ASLR put those slabs, so failures are intermittent and get likelier
// the more modules a session JITs and the more fragmented its address space
// becomes -- worst on large LLMs and on hosts that build many sessions in one
// process.
//
// The fix is SectionMemoryManager's second constructor argument. With
// ReserveAlloc = true, needsToReserveAllocationSpace() returns true,
// RuntimeDyld pre-computes the totals and calls reserveAllocationSpace, and the
// manager takes ONE mapped block and carves code, then rodata, then rwdata out
// of it in that order -- exactly the precondition RuntimeDyldCOFFX86_64
// documents. Since LLJIT builds a fresh manager per object, every RuntimeDyld
// instance then sees a contiguous, correctly ordered image whose base really is
// its lowest section.
//
// Not switching to JITLink instead: its COFF backend adds __ImageBase as a weak
// *external* symbol (COFFLinkGraphBuilder::addImageBaseSymbol) and expects the
// client to define it. Nothing in a plain LLJIT does, so it resolves to 0, the
// Pointer32NB -> Pointer32 lowering subtracts nothing, and every link fails --
// deterministically, which is worse than the status quo. Upstream's own
// COFF_addr32nb_reloc.test spells out the requirement: JITLink needs both
// `-abs __ImageBase=<addr>` and a slab reserved at that same address, i.e. a
// custom JITLinkMemoryManager, or the full COFFPlatform and the ORC runtime.
// Not worth it when one bool restores the guarantee RuntimeDyld asks for.
//
// Set HIPDNN_EP_JIT_UNRESERVED=1 to fall back to the stock LLJIT layer.

#ifdef _WIN32
// A functor rather than a lambda because LLJITBuilderState::
// ObjectLinkingLayerCreator changed arity: through LLVM 22 it is
// `(ExecutionSession &)`, from LLVM 23 it is
// `(ExecutionSession &, jitlink::JITLinkMemoryManager &)` -- the extra argument
// being of no use to an RTDyld-based layer. Supplying both call operators binds
// to either std::function without a version macro; the static_asserts below
// keep that property from rotting.
struct ReservingObjectLayerCreator {
  using Result = llvm::Expected<std::unique_ptr<llvm::orc::ObjectLayer>>;

  Result operator()(llvm::orc::ExecutionSession &es) const { return make(es); }

  Result operator()(llvm::orc::ExecutionSession &es,
                    llvm::jitlink::JITLinkMemoryManager &) const {
    return make(es);
  }

private:
  static Result make(llvm::orc::ExecutionSession &es) {
    auto get_mem_mgr = [](const llvm::MemoryBuffer &) {
      return std::make_unique<llvm::SectionMemoryManager>(
          /*MM=*/nullptr, /*ReserveAlloc=*/true);
    };
    auto layer = std::make_unique<llvm::orc::RTDyldObjectLinkingLayer>(
        es, std::move(get_mem_mgr));
    // Both are what LLJIT::createObjectLinkingLayer sets for COFF; setting a
    // creator bypasses that code, so repeat them here.
    layer->setOverrideObjectFlagsWithResponsibilityFlags(true);
    layer->setAutoClaimResponsibilityForObjectSymbols(true);
    return std::unique_ptr<llvm::orc::ObjectLayer>(std::move(layer));
  }
};

static_assert(std::is_invocable_r_v<ReservingObjectLayerCreator::Result,
                                    ReservingObjectLayerCreator,
                                    llvm::orc::ExecutionSession &>,
              "ObjectLinkingLayerCreator arity for LLVM <= 22");
static_assert(
    std::is_invocable_r_v<
        ReservingObjectLayerCreator::Result, ReservingObjectLayerCreator,
        llvm::orc::ExecutionSession &, llvm::jitlink::JITLinkMemoryManager &>,
    "ObjectLinkingLayerCreator arity for LLVM >= 23");
#endif

// Machine code for a module, stored on disk under a content key. Modules opt in
// by carrying an identifier of the form "objcache:<hex key>"; the key covers
// the bitcode, the target and the LLVM version, so a stale object is never
// matched. The embedded runtime.bc is the same in every model module, which
// makes it the main beneficiary: it is code-generated once instead of once per
// LlvmIrJit.
class DiskObjectCache : public llvm::ObjectCache {
public:
  explicit DiskObjectCache(std::string dir) : dir_(std::move(dir)) {}

  void notifyObjectCompiled(const llvm::Module *m,
                            llvm::MemoryBufferRef obj) override {
    const std::string path = pathFor(m);
    if (path.empty())
      return;
    // Write-then-rename so a concurrent reader never sees a partial object.
    llvm::SmallString<256> tmp;
    int fd = -1;
    if (llvm::sys::fs::createUniqueFile(path + ".%%%%%%.tmp", fd, tmp))
      return;
    {
      llvm::raw_fd_ostream out(fd, /*shouldClose=*/true);
      out << obj.getBuffer();
      if (out.has_error()) {
        out.clear_error();
        llvm::sys::fs::remove(tmp);
        return;
      }
    }
    if (llvm::sys::fs::rename(tmp, path))
      llvm::sys::fs::remove(tmp);
  }

  std::unique_ptr<llvm::MemoryBuffer>
  getObject(const llvm::Module *m) override {
    const std::string path = pathFor(m);
    if (path.empty())
      return nullptr;
    auto buf = llvm::MemoryBuffer::getFile(path, /*IsText=*/false,
                                           /*RequiresNullTerminator=*/false);
    if (!buf)
      return nullptr;
    return std::move(*buf);
  }

private:
  std::string pathFor(const llvm::Module *m) const {
    llvm::StringRef id = m->getModuleIdentifier();
    if (!id.consume_front("objcache:"))
      return {};
    llvm::SmallString<256> path(dir_);
    llvm::sys::path::append(path, id + ".o");
    return std::string(path);
  }

  std::string dir_;
};

llvm::orc::LLJITBuilder makeLLJITBuilder(llvm::ObjectCache *object_cache) {
  llvm::orc::LLJITBuilder builder;

  if (object_cache) {
    builder.setCompileFunctionCreator(
        [object_cache](llvm::orc::JITTargetMachineBuilder jtmb)
            -> llvm::Expected<
                std::unique_ptr<llvm::orc::IRCompileLayer::IRCompiler>> {
          return std::make_unique<llvm::orc::ConcurrentIRCompiler>(
              std::move(jtmb), object_cache);
        });
  }

#ifdef _WIN32
  if (hipdnn_ep::env_enabled("HIPDNN_EP_JIT_UNRESERVED")) {
    LOG(WARNING) << "LlvmIrJit: HIPDNN_EP_JIT_UNRESERVED=1 -- using the stock "
                    "LLJIT memory manager; IMAGE_REL_AMD64_ADDR32NB aborts are "
                    "possible.";
    return builder;
  }

  builder.setObjectLinkingLayerCreator(ReservingObjectLayerCreator{});
#endif

  return builder;
}

#ifdef _WIN32

// Windows-only: the bitcode references MSVC allocator helpers and the
// std::type_info vtable that no DLL exports (the latter via std::bad_alloc
// unwind metadata, even under -fno-rtti). Define them as absolute symbols
// pointing inside this DLL. Linux resolves these from libstdc++ via the
// process search generator, so the shim is a no-op there.
llvm::Error installPlatformSymbolShims(llvm::orc::LLJIT &jit) {
  llvm::orc::SymbolMap absolute_syms;
  auto add = [&](llvm::StringRef name, void *addr) {
    absolute_syms[jit.getExecutionSession().intern(name)] =
        llvm::orc::ExecutorSymbolDef(
            llvm::orc::ExecutorAddr(reinterpret_cast<uintptr_t>(addr)),
            llvm::JITSymbolFlags::Exported | llvm::JITSymbolFlags::Absolute);
  };

  void *op_new_sz =
      reinterpret_cast<void *>(static_cast<void *(*)(size_t)>(::operator new));
  void *op_delete = reinterpret_cast<void *>(
      static_cast<void (*)(void *) noexcept>(::operator delete));
  void *op_delete_sz = reinterpret_cast<void *>(
      static_cast<void (*)(void *, size_t) noexcept>(::operator delete));
  add("??2@YAPEAX_K@Z", op_new_sz);     // operator new(size_t)
  add("??3@YAXPEAX@Z", op_delete);      // operator delete(void*)
  add("??3@YAXPEAX_K@Z", op_delete_sz); // operator delete(void*, size_t)

  // Read the `std::type_info` vtable pointer out of a live polymorphic
  // instance; `typeid(int)` shares the vtable with every other
  // `type_info` in the same image (MSVC ABI).
  const std::type_info &ti = typeid(int);
  void *type_info_vtbl =
      *reinterpret_cast<void *const *>(static_cast<const void *>(&ti));
  add("??_7type_info@@6B@", type_info_vtbl);

  return jit.getMainJITDylib().define(
      llvm::orc::absoluteSymbols(std::move(absolute_syms)));
}

#else // !_WIN32

inline llvm::Error installPlatformSymbolShims(llvm::orc::LLJIT & /*jit*/) {
  return llvm::Error::success();
}

#endif // _WIN32

// Runtime facilities that require host-native state or dynamic loading are
// defined outside runtime.bc (lib/Runtime/tls_stream.cpp and roctx_shim.cpp).
// Register them as absolute symbols: this guarantees resolution without
// export-table/process-generator quirks, and the references force their archive
// objects into the host image (EP DLL / hip-test / hip-inspect).
extern "C" void *hipdnn_ep_get_current_stream(void);
extern "C" void hipdnn_ep_set_current_stream(void *stream);
extern "C" int hipdnn_ep_roctx_range_push(const char *name);
extern "C" void hipdnn_ep_roctx_range_pop(void);
extern "C" int hipdnn_ep_roctx_enabled(void);
extern "C" void hipdnn_ep_roctx_mark(const char *name);

llvm::Error installRuntimeNativeShims(llvm::orc::LLJIT &jit) {
  llvm::orc::SymbolMap syms;
  auto add = [&](llvm::StringRef name, void *addr) {
    syms[jit.getExecutionSession().intern(name)] = llvm::orc::ExecutorSymbolDef(
        llvm::orc::ExecutorAddr(reinterpret_cast<uintptr_t>(addr)),
        llvm::JITSymbolFlags::Exported | llvm::JITSymbolFlags::Absolute);
  };
  add("hipdnn_ep_get_current_stream",
      reinterpret_cast<void *>(&hipdnn_ep_get_current_stream));
  add("hipdnn_ep_set_current_stream",
      reinterpret_cast<void *>(&hipdnn_ep_set_current_stream));
  add("hipdnn_ep_roctx_range_push",
      reinterpret_cast<void *>(&hipdnn_ep_roctx_range_push));
  add("hipdnn_ep_roctx_range_pop",
      reinterpret_cast<void *>(&hipdnn_ep_roctx_range_pop));
  add("hipdnn_ep_roctx_enabled",
      reinterpret_cast<void *>(&hipdnn_ep_roctx_enabled));
  add("hipdnn_ep_roctx_mark", reinterpret_cast<void *>(&hipdnn_ep_roctx_mark));
  return jit.getMainJITDylib().define(
      llvm::orc::absoluteSymbols(std::move(syms)));
}

// Per-JIT atexit interposer. Static dtors registered from runtime.bc's
// @llvm.global_ctors must run before ~LlvmIrJit unmaps the JIT slab; routing
// __cxa_atexit/atexit here captures them per-JIT instead of letting them
// dangle in libc/ucrt (Linux faults in __run_exit_handlers otherwise).
struct AtexitEntry {
  void *fn;
  void *arg;
  bool has_arg; // true: __cxa_atexit shape; false: atexit shape
};

thread_local std::vector<AtexitEntry> *tls_current_atexit_list = nullptr;

extern "C" int bitcodeJitCxaAtexit(void (*fn)(void *), void *arg,
                                   void * /*dso*/) noexcept {
  if (tls_current_atexit_list && fn) {
    tls_current_atexit_list->push_back(
        {reinterpret_cast<void *>(fn), arg, /*has_arg=*/true});
  }
  return 0;
}

extern "C" int bitcodeJitAtexit(void (*fn)(void)) noexcept {
  if (tls_current_atexit_list && fn) {
    tls_current_atexit_list->push_back(
        {reinterpret_cast<void *>(fn), nullptr, /*has_arg=*/false});
  }
  return 0;
}

void defineShimOrSkip(llvm::orc::LLJIT &jit, llvm::StringRef name, void *addr) {
  llvm::orc::SymbolMap one;
  one[jit.getExecutionSession().intern(name)] = llvm::orc::ExecutorSymbolDef(
      llvm::orc::ExecutorAddr(reinterpret_cast<uintptr_t>(addr)),
      llvm::JITSymbolFlags::Exported | llvm::JITSymbolFlags::Absolute);
  auto err =
      jit.getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(one)));
  if (!err)
    return;
  // LLJIT's platform pre-defines `atexit`; skip on duplicate and let
  // its `runDestructors()` run that list during `deinitialize()`. The
  // duplicate Error type isn't stable across LLVM versions, hence the
  // string match.
  std::string msg = llvm::toString(std::move(err));
  if (msg.find("duplicate definition") == std::string::npos) {
    LOG(WARNING) << "LlvmIrJit::installAtexitShims: define " << name.str()
                 << " failed: " << msg;
  }
}

void installAtexitShims(llvm::orc::LLJIT &jit) {
  defineShimOrSkip(jit, "atexit", reinterpret_cast<void *>(&bitcodeJitAtexit));
  defineShimOrSkip(jit, "__cxa_atexit",
                   reinterpret_cast<void *>(&bitcodeJitCxaAtexit));
}

// Absolute directory of the EP DLL/SO that owns this code. Per-arch kernel
// libs install side-by-side with it, so anchoring dlopen here avoids relying
// on the loader's search path. Empty string on failure.
std::string thisModuleDirectory() {
#ifdef _WIN32
  HMODULE mod = nullptr;
  if (!::GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCSTR>(&installAtexitShims),
                            &mod)) {
    return {};
  }
  char buf[MAX_PATH] = {};
  DWORD n = ::GetModuleFileNameA(mod, buf, sizeof(buf));
  if (n == 0 || n >= sizeof(buf))
    return {};
  std::string path(buf, n);
  auto slash = path.find_last_of("\\/");
  return (slash == std::string::npos) ? std::string{} : path.substr(0, slash);
#else
  ::Dl_info info{};
  if (!::dladdr(reinterpret_cast<void *>(&installAtexitShims), &info) ||
      !info.dli_fname) {
    return {};
  }
  std::string path = info.dli_fname;
  auto slash = path.find_last_of('/');
  return (slash == std::string::npos) ? std::string{} : path.substr(0, slash);
#endif
}

#ifdef HIPDNN_EP_LINK_HIP_HOST
// Active GPU ISA name, e.g. "gfx1100" (the ":<feature>" suffix stripped).
// Falls back to gfx1151 on any failure (incl. the empty gcnArchName seen on
// some Windows TheRock builds).
std::string detectCustomKernelArch() {
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, 0) != hipSuccess) {
    LOG(WARNING) << "LlvmIrJit::detectCustomKernelArch: "
                    "hipGetDeviceProperties failed; defaulting to gfx1151";
    return "gfx1151";
  }
  std::string arch = prop.gcnArchName;
  if (arch.empty()) {
    LOG(WARNING) << "LlvmIrJit::detectCustomKernelArch: gcnArchName empty; "
                    "defaulting to gfx1151";
    return "gfx1151";
  }
  if (auto colon = arch.find(':'); colon != std::string::npos)
    arch.resize(colon); // "gfx1100:sramecc+:xnack-" -> "gfx1100"
  return arch;
}

std::string genericTargetFor(llvm::StringRef arch) {
  return llvm::StringSwitch<std::string>(arch)
      .Cases({"gfx900", "gfx902", "gfx904", "gfx906", "gfx909", "gfx90c"},
             "gfx9-generic")
      .Cases({"gfx942", "gfx950"}, "gfx9-4-generic")
      .Cases({"gfx1010", "gfx1011", "gfx1012", "gfx1013"}, "gfx10-1-generic")
      .Cases({"gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035",
              "gfx1036"},
             "gfx10-3-generic")
      .Cases({"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151",
              "gfx1152", "gfx1153"},
             "gfx11-generic")
      .Cases({"gfx1170", "gfx1171", "gfx1172"}, "gfx11-7-generic")
      .Cases({"gfx1200", "gfx1201"}, "gfx12-generic")
      .Default("");
}
#endif // HIPDNN_EP_LINK_HIP_HOST

// Resolve a plugin's addLibrary() argument to a file on disk. Accepts a path
// that already exists as-is, or a bare name resolved against the plugin's
// addLibraryPath() dirs using the platform's library naming (mirroring what the
// native lld-link path resolves). Empty string when nothing matches.
std::string resolvePluginLibrary(llvm::StringRef nameOrPath,
                                 llvm::ArrayRef<std::string> searchPaths) {
  if (llvm::sys::fs::exists(nameOrPath))
    return nameOrPath.str();

  std::string name = nameOrPath.str();
  std::vector<std::string> candidates;
#ifdef _WIN32
  candidates = {name + ".dll", name + ".lib"};
#else
  candidates = {"lib" + name + ".so", "lib" + name + ".a"};
#endif
  for (const std::string &dir : searchPaths) {
    for (const std::string &cand : candidates) {
      llvm::SmallString<256> full(dir);
      llvm::sys::path::append(full, cand);
      if (llvm::sys::fs::exists(full))
        return std::string(full.data(), full.size());
    }
  }
  return {};
}

// A shared library is loaded into the JIT via DynamicLibrarySearchGenerator; a
// static archive via StaticLibraryDefinitionGenerator. Dispatch on extension.
bool isSharedLibraryFile(llvm::StringRef path) {
#ifdef _WIN32
  return path.ends_with_insensitive(".dll");
#else
  return path.ends_with(".so") || path.contains(".so.");
#endif
}

// Install symbol search generators on the JIT's main JITDylib, in priority
// order: per-OS ROCm libs, the per-arch kernel DLL/SO, plugin-contributed
// libraries, then the process image.
// The kernel DLL is added before the process generator so its hip_* launchers
// win over any look-alike symbol in another loaded module. Returns false only
// when a mandatory load fails.
bool installSearchGenerators(llvm::orc::LLJIT &jit) {
  auto &jd = jit.getMainJITDylib();
  const char global_prefix = jit.getDataLayout().getGlobalPrefix();

  std::string last_load_error;
  auto loadFirst = [&](llvm::ArrayRef<const char *> names) {
    for (const char *lib : names) {
      auto gen =
          llvm::orc::DynamicLibrarySearchGenerator::Load(lib, global_prefix);
      if (!gen) {
        last_load_error = llvm::toString(gen.takeError());
        continue;
      }
      jd.addGenerator(std::move(*gen));
      return true;
    }
    return false;
  };

  // ROCm libs the runtime calls into (the EP only imports amdhip64 directly).
  // A missing lib is tolerated: a model that never touches it still JITs.
  const std::vector<std::vector<const char *>> rocm_libs = {
#ifdef _WIN32
      {"hipblaslt.dll", "libhipblaslt.dll"},
#else
      {"libhipblaslt.so"},
#endif
  };
  for (const std::vector<const char *> &names : rocm_libs) {
    if (loadFirst(names))
      continue;
    std::string tried;
    for (const char *lib : names) {
      if (!tried.empty())
        tried += ", ";
      tried += lib;
    }
    if (hipdnn_ep::env_enabled("HIPDNN_EP_DEBUG")) {
      LOG(WARNING) << "LlvmIrJit: Load(" << tried
                   << ") failed: " << last_load_error
                   << "; models needing it will fail at lookup.";
    }
  }

#ifdef HIPDNN_EP_LOAD_KERNEL_DLLS
  {
    const std::string arch = detectCustomKernelArch();
    std::vector<std::string> archs{arch};
    if (std::string generic = genericTargetFor(arch); !generic.empty()) {
      archs.push_back(std::move(generic));
    }

    const std::string dir = thisModuleDirectory();
    std::string tried;
    bool loaded = false;
    for (const std::string &candidate_arch : archs) {
#ifdef _WIN32
      const std::string basename = "custom_kernels_" + candidate_arch + ".dll";
      const char sep = '\\';
#else
      const std::string basename =
          "libcustom_kernels_" + candidate_arch + ".so";
      const char sep = '/';
#endif
      std::string kernel_lib = dir;
      if (!kernel_lib.empty()) {
        kernel_lib.push_back(sep);
      }
      kernel_lib += basename;

      auto gen = llvm::orc::DynamicLibrarySearchGenerator::Load(
          kernel_lib.c_str(), global_prefix);
      if (!gen) {
        if (!tried.empty()) {
          tried += ", ";
        }
        tried += basename + " (" + llvm::toString(gen.takeError()) + ")";
        continue;
      }
      jd.addGenerator(std::move(*gen));
      loaded = true;
      break;
    }
    if (!loaded) {
      LOG(ERROR) << "LlvmIrJit: no custom kernel library loadable for arch="
                 << arch << " in " << dir << "; tried " << tried;
      return false;
    }
  }
#endif // HIPDNN_EP_LOAD_KERNEL_DLLS

  // Plugin-contributed libraries (addLibrary / addLibraryPath): load each so a
  // plugin's kernel/host symbols resolve, the same way the in-tree
  // custom_kernels dylib is loaded above -- a shared lib via
  // DynamicLibrarySearchGenerator, a static archive via
  // StaticLibraryDefinitionGenerator. Added before the process generator so a
  // plugin symbol is preferred over a coincidental process-image look-alike.
  // No-op when no plugin contributed a library.
  {
    // SmallVector<std::string> binds to the ArrayRef parameter directly.
    auto searchPaths = ::hip::compiler::pluginLibraryPaths();
    for (llvm::StringRef lib : ::hip::compiler::pluginLibraries()) {
      std::string file = resolvePluginLibrary(lib, searchPaths);
      if (file.empty()) {
        LOG(WARNING) << "LlvmIrJit: plugin library '" << lib.str()
                     << "' not found on its search paths; symbols it provides "
                        "will fail at lookup.";
        continue;
      }
      if (isSharedLibraryFile(file)) {
        auto gen = llvm::orc::DynamicLibrarySearchGenerator::Load(
            file.c_str(), global_prefix);
        if (!gen) {
          LOG(ERROR) << "LlvmIrJit: plugin library Load(" << file
                     << ") failed: " << llvm::toString(gen.takeError());
          return false;
        }
        jd.addGenerator(std::move(*gen));
      } else {
        auto gen = llvm::orc::StaticLibraryDefinitionGenerator::Load(
            jit.getObjLinkingLayer(), file.c_str());
        if (!gen) {
          LOG(ERROR) << "LlvmIrJit: plugin static library Load(" << file
                     << ") failed: " << llvm::toString(gen.takeError());
          return false;
        }
        jd.addGenerator(std::move(*gen));
      }
    }
  }

#ifdef _WIN32
  // Pin the C runtime to the shared UCRT before the process generator (ORC
  // tries generators in add-order). Binds the runtime's stdio family to the
  // same UCRT that owns the stderr/_iob FILE; otherwise the process search
  // picks legacy msvcrt.dll's fputs over a ucrtbase FILE -> heap corruption
  // under perf=1. Match this build's CRT: debug (/MTd, /MDd; _DEBUG) ships
  // ucrtbased.dll, release ships ucrtbase.dll. operator new/delete and
  // type_info stay pinned to the EP DLL via the absolute shims (which outrank
  // generators), so the C++ heap is untouched.
#ifdef _DEBUG
  constexpr const char *kUcrtDll = "ucrtbased.dll";
#else
  constexpr const char *kUcrtDll = "ucrtbase.dll";
#endif
  if (auto ucrt = llvm::orc::DynamicLibrarySearchGenerator::Load(
          kUcrtDll, global_prefix)) {
    jd.addGenerator(std::move(*ucrt));
  } else {
    LOG(INFO) << "LlvmIrJit: Load(" << kUcrtDll
              << ") failed: " << llvm::toString(ucrt.takeError())
              << "; stdio may bind to a foreign CRT under perf=1.";
  }
#endif // _WIN32

  // Process image: EP DLL, amdhip64, the libs above, the CRT, ORT, ...
  auto gen = llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
      global_prefix);
  if (!gen) {
    LOG(ERROR) << "LlvmIrJit: process search generator failed: "
               << llvm::toString(gen.takeError());
    return false;
  }
  jd.addGenerator(std::move(*gen));
  return true;
}

// The on-disk object cache for `dir` (none when `dir` is empty or unusable),
// with the target part of its keys.
struct ObjectCacheSetup {
  std::unique_ptr<llvm::ObjectCache> cache;
  std::string target_key;
};

ObjectCacheSetup makeObjectCache(const std::string &dir) {
  ObjectCacheSetup setup;
  if (dir.empty() || llvm::sys::fs::create_directories(dir))
    return setup;
  auto jtmb = llvm::orc::JITTargetMachineBuilder::detectHost();
  if (!jtmb) {
    llvm::consumeError(jtmb.takeError());
    return setup;
  }
  setup.target_key = jtmb->getTargetTriple().str() + "|" + jtmb->getCPU() +
                     "|" + jtmb->getFeatures().getString() +
                     "|" LLVM_VERSION_STRING;
  setup.cache = std::make_unique<DiskObjectCache>(dir);
  return setup;
}

// Resolves symbols that a model module imports from the process-wide runtime
// JIT (see sharedRuntimeJit).
class SharedRuntimeGenerator : public llvm::orc::DefinitionGenerator {
public:
  explicit SharedRuntimeGenerator(llvm::orc::LLJIT &runtime)
      : runtime_(runtime) {}

  llvm::Error
  tryToGenerate(llvm::orc::LookupState &, llvm::orc::LookupKind,
                llvm::orc::JITDylib &jd, llvm::orc::JITDylibLookupFlags,
                const llvm::orc::SymbolLookupSet &symbols) override {
    llvm::orc::ExecutionSession &es = runtime_.getExecutionSession();
    llvm::orc::SymbolMap found;
    for (const auto &entry : symbols) {
      auto sym =
          es.lookup({&runtime_.getMainJITDylib()}, es.intern(*entry.first));
      if (!sym) {
        llvm::consumeError(sym.takeError());
        continue;
      }
      found[entry.first] = llvm::orc::ExecutorSymbolDef(
          sym->getAddress(),
          llvm::JITSymbolFlags::Exported | llvm::JITSymbolFlags::Absolute);
    }
    if (found.empty())
      return llvm::Error::success();
    return jd.define(llvm::orc::absoluteSymbols(std::move(found)));
  }

private:
  llvm::orc::LLJIT &runtime_;
};

// An LLJIT with the shims and library search generators every module needs.
// `runtime`, when given, resolves the embedded runtime's symbols ahead of the
// libraries.
llvm::Expected<std::unique_ptr<llvm::orc::LLJIT>>
makeJit(llvm::ObjectCache *object_cache, llvm::orc::LLJIT *runtime) {
  auto jit_or_err = makeLLJITBuilder(object_cache).create();
  if (!jit_or_err)
    return jit_or_err.takeError();
  auto jit = std::move(*jit_or_err);
  if (auto err = installPlatformSymbolShims(*jit))
    return std::move(err);
  installAtexitShims(*jit);
  if (auto err = installRuntimeNativeShims(*jit))
    return std::move(err);
  if (runtime)
    jit->getMainJITDylib().addGenerator(
        std::make_unique<SharedRuntimeGenerator>(*runtime));
  if (!installSearchGenerators(*jit))
    return llvm::make_error<llvm::StringError>(
        "library search generators failed", llvm::inconvertibleErrorCode());
  return std::move(jit);
}

// Parses a .bc blob and stamps the JIT's host triple/datalayout onto it. The
// per-model module is emitted with both stripped (see LLVMBackend::
// emitLlvmIr); without the stamp IRCompileLayer rejects the module.
std::unique_ptr<llvm::Module> parseAndStamp(llvm::LLVMContext &ctx,
                                            llvm::orc::LLJIT &jit,
                                            const ObjectCacheSetup &cache,
                                            llvm::StringRef bytes,
                                            const std::string &name) {
  auto buf = llvm::MemoryBuffer::getMemBufferCopy(bytes, name);
  auto mod_or_err = llvm::parseBitcodeFile(buf->getMemBufferRef(), ctx);
  if (!mod_or_err) {
    LOG(ERROR) << "LlvmIrJit::create: parse " << name
               << " failed: " << llvm::toString(mod_or_err.takeError());
    return nullptr;
  }
  auto mod = std::move(*mod_or_err);
  mod->setSourceFileName(name);
  mod->setDataLayout(jit.getDataLayout());
  mod->setTargetTriple(jit.getTargetTriple());
  if (cache.cache) {
    const std::string keyed = cache.target_key + "|" + bytes.str();
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx",
                  static_cast<unsigned long long>(
                      llvm::xxh3_64bits(llvm::ArrayRef<uint8_t>(
                          reinterpret_cast<const uint8_t *>(keyed.data()),
                          keyed.size()))));
    mod->setModuleIdentifier(std::string("objcache:") + hex);
  }
  return mod;
}

// Parses runtime.bc and the plugin-contributed runtime bitcode
// (addRuntimeBitcode) into `ctx`, in the order they must be added: runtime
// first so the model's hipdnn_ep_* references resolve, then the plugins, whose
// wrap_* definitions the native linkRuntime merge would otherwise provide.
// Vendors must prefix their symbols: two modules defining the same name in one
// JITDylib is a duplicate-definition error, so the native path's
// OverrideFromSrc shadowing is not available under JIT.
bool parseRuntimeModules(llvm::LLVMContext &ctx, llvm::orc::LLJIT &jit,
                         const ObjectCacheSetup &cache,
                         std::vector<std::unique_ptr<llvm::Module>> &out) {
  if (runtime_bc_data_size == 0) {
    LOG(ERROR) << "LlvmIrJit::create: embedded runtime.bc is empty -- EP DLL "
                  "built without Clang; per-model hipdnn_ep_runtime_* symbols "
                  "have nowhere to resolve. Rebuild with Clang.";
    return false;
  }
  auto runtime_module = parseAndStamp(
      ctx, jit, cache,
      llvm::StringRef(reinterpret_cast<const char *>(runtime_bc_data),
                      runtime_bc_data_size),
      "runtime.bc");
  if (!runtime_module)
    return false;
  out.push_back(std::move(runtime_module));
  unsigned idx = 0;
  for (const auto &buf : ::hip::compiler::pluginBitcodeBuffers()) {
    auto plugin_module = parseAndStamp(
        ctx, jit, cache,
        llvm::StringRef(static_cast<const char *>(buf.data), buf.sizeBytes),
        "plugin." + std::to_string(idx++) + ".bc");
    if (!plugin_module)
      return false;
    out.push_back(std::move(plugin_module));
  }
  return true;
}

// Runs @llvm.global_ctors (ORC doesn't do this automatically); skipping it
// leaves static caches zero-filled. The atexit shims capture the dtor
// registrations into `atexit_dtors`.
llvm::Error initializeJit(llvm::orc::LLJIT &jit,
                          std::vector<AtexitEntry> &atexit_dtors) {
  auto *prev_atexit_list = tls_current_atexit_list;
  tls_current_atexit_list = &atexit_dtors;
  auto err = jit.initialize(jit.getMainJITDylib());
  tls_current_atexit_list = prev_atexit_list;
  return err;
}

// The process-wide JIT holding the embedded runtime for share_runtime modules,
// created on first use. It is never destroyed: its code serves every such
// module until the process exits, and its static destructors must not run
// after the HIP runtime has been torn down.
llvm::orc::LLJIT *sharedRuntimeJit(const std::string &object_cache_dir) {
  static std::mutex mutex;
  static llvm::orc::LLJIT *runtime = nullptr;
  static bool attempted = false;
  std::lock_guard<std::mutex> lock(mutex);
  if (attempted)
    return runtime;
  attempted = true;

  auto *cache = new ObjectCacheSetup(makeObjectCache(object_cache_dir));
  auto jit_or_err = makeJit(cache->cache.get(), nullptr);
  if (!jit_or_err) {
    LOG(ERROR) << "LlvmIrJit: shared runtime JIT failed: "
               << llvm::toString(jit_or_err.takeError());
    return nullptr;
  }
  auto jit = std::move(*jit_or_err);
  auto context = std::make_unique<llvm::LLVMContext>();
  std::vector<std::unique_ptr<llvm::Module>> modules;
  if (!parseRuntimeModules(*context, *jit, *cache, modules))
    return nullptr;
  auto tsc = llvm::orc::ThreadSafeContext(std::move(context));
  for (auto &module : modules) {
    if (auto err = jit->addIRModule(
            llvm::orc::ThreadSafeModule(std::move(module), tsc))) {
      LOG(ERROR) << "LlvmIrJit: shared runtime addIRModule failed: "
                 << llvm::toString(std::move(err));
      return nullptr;
    }
  }
  static std::vector<AtexitEntry> atexit_dtors;
  if (auto err = initializeJit(*jit, atexit_dtors)) {
    LOG(ERROR) << "LlvmIrJit: shared runtime initialize failed: "
               << llvm::toString(std::move(err));
    return nullptr;
  }
  runtime = jit.release();
  return runtime;
}

} // namespace

// PImpl keeps the LLVM ORC headers out of LlvmIrJit.h.
struct LlvmIrJit::Impl {
  // Declared before `jit`: the compiler holds a raw pointer to it.
  std::unique_ptr<llvm::ObjectCache> object_cache;
  std::unique_ptr<llvm::orc::LLJIT> jit;
  std::vector<AtexitEntry> atexit_dtors;
  bool initialized = false;
};

LlvmIrJit::LlvmIrJit() : impl_(std::make_unique<Impl>()) {}

LlvmIrJit::~LlvmIrJit() {
  if (impl_ && impl_->jit && impl_->initialized) {
    // LIFO-drain JIT'd dtors before the slab unmaps in LLJIT teardown.
    for (auto it = impl_->atexit_dtors.rbegin();
         it != impl_->atexit_dtors.rend(); ++it) {
      if (!it->fn)
        continue;
      if (it->has_arg) {
        reinterpret_cast<void (*)(void *)>(it->fn)(it->arg);
      } else {
        reinterpret_cast<void (*)(void)>(it->fn)();
      }
    }
    impl_->atexit_dtors.clear();

    if (auto err = impl_->jit->deinitialize(impl_->jit->getMainJITDylib())) {
      LOG(WARNING) << "LlvmIrJit::~LlvmIrJit: deinitialize failed: "
                   << llvm::toString(std::move(err));
    }
  }
}

std::unique_ptr<LlvmIrJit>
LlvmIrJit::create(const std::vector<uint8_t> &bitcode,
                  const std::string &module_name,
                  const std::string &object_cache_dir, bool share_runtime) {
  ensureLLVMNativeTargetInitialized();

  llvm::orc::LLJIT *shared_runtime = nullptr;
  if (share_runtime) {
    shared_runtime = sharedRuntimeJit(object_cache_dir);
    if (!shared_runtime)
      return nullptr;
  }

  ObjectCacheSetup cache = makeObjectCache(object_cache_dir);

  // LLJIT auto-selects the object linking layer by triple
  // (LLJITBuilderState::prepareForConstruction): RuntimeDyld on Windows
  // (x86_64 COFF), JITLink on Linux (x86_64 ELF). Both are linked in (see this
  // dir's CMakeLists) for that reason. makeLLJITBuilder keeps that choice but
  // fixes the Windows memory layout; see the comment there.
  auto jit_or_err = makeJit(cache.cache.get(), shared_runtime);
  if (!jit_or_err) {
    LOG(ERROR) << "LlvmIrJit::create: JIT setup failed: "
               << llvm::toString(jit_or_err.takeError());
    return nullptr;
  }
  auto jit = std::move(*jit_or_err);

  // runtime.bc and the per-model bitcode share one LLVMContext so cross-module
  // type identity holds (LLVM interns types per-context).
  auto context = std::make_unique<llvm::LLVMContext>();
  auto module = parseAndStamp(
      *context, *jit, cache,
      llvm::StringRef(reinterpret_cast<const char *>(bitcode.data()),
                      bitcode.size()),
      module_name);
  if (!module)
    return nullptr;
  std::vector<std::unique_ptr<llvm::Module>> runtime_modules;
  if (!shared_runtime &&
      !parseRuntimeModules(*context, *jit, cache, runtime_modules))
    return nullptr;

  auto tsc = llvm::orc::ThreadSafeContext(std::move(context));
  for (auto &runtime_module : runtime_modules) {
    if (auto err = jit->addIRModule(
            llvm::orc::ThreadSafeModule(std::move(runtime_module), tsc))) {
      LOG(ERROR) << "LlvmIrJit::create: addIRModule(runtime) failed: "
                 << llvm::toString(std::move(err));
      return nullptr;
    }
  }
  if (auto err = jit->addIRModule(
          llvm::orc::ThreadSafeModule(std::move(module), tsc))) {
    LOG(ERROR) << "LlvmIrJit::create: addIRModule failed: "
               << llvm::toString(std::move(err));
    return nullptr;
  }

  std::unique_ptr<LlvmIrJit> result(new LlvmIrJit());
  if (auto init_err = initializeJit(*jit, result->impl_->atexit_dtors)) {
    LOG(ERROR) << "LlvmIrJit::create: initialize (global_ctors) failed: "
               << llvm::toString(std::move(init_err));
    return nullptr;
  }

  result->impl_->object_cache = std::move(cache.cache);
  result->impl_->jit = std::move(jit);
  result->impl_->initialized = true;
  return result;
}

void *LlvmIrJit::lookup_raw(const char *name) const {
  if (!impl_ || !impl_->jit || !name)
    return nullptr;

  auto sym_or_err = impl_->jit->lookup(name);
  if (!sym_or_err) {
    llvm::consumeError(sym_or_err.takeError());
    return nullptr;
  }
  return reinterpret_cast<void *>(
      static_cast<uintptr_t>(sym_or_err->getValue()));
}

} // namespace mlir_compilation::customop
