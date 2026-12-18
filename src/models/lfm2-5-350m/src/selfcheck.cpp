// See selfcheck.h.
#include "selfcheck.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iterator>
#include <unistd.h>
#ifdef __ANDROID__
#include <elf.h>
#include <link.h>
#include <sys/system_properties.h>
#endif

namespace {

const char* kDir = "kernel_cache";
const char* kPrefix = "selfcheck-";

std::string g_model;

#ifdef __ANDROID__
void build_id_anchor() {}

// dl_iterate_phdr callback: the GNU build id of the object that contains this very code. (The first
// object reported is NOT always the executable: on Android 11 it is the system linker.)
int find_own_build_id(struct dl_phdr_info* info, size_t, void* data) {
  const ElfW(Addr) self = reinterpret_cast<ElfW(Addr)>(&build_id_anchor);
  bool mine = false;
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr)& ph = info->dlpi_phdr[i];
    if (ph.p_type == PT_LOAD && self >= info->dlpi_addr + ph.p_vaddr && self < info->dlpi_addr + ph.p_vaddr + ph.p_memsz)
      mine = true;
  }
  if (!mine) return 0;  // next object
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr)& ph = info->dlpi_phdr[i];
    if (ph.p_type != PT_NOTE) continue;
    const char* p = reinterpret_cast<const char*>(info->dlpi_addr + ph.p_vaddr);
    const char* end = p + ph.p_memsz;
    while (p + sizeof(ElfW(Nhdr)) <= end) {
      const auto* nh = reinterpret_cast<const ElfW(Nhdr)*>(p);
      const char* name = p + sizeof(*nh);
      const char* desc = name + ((nh->n_namesz + 3) & ~3u);
      const char* next = desc + ((nh->n_descsz + 3) & ~3u);
      if (next > end || next <= p) break;
      if (nh->n_type == NT_GNU_BUILD_ID && nh->n_namesz == 4 && std::memcmp(name, "GNU", 4) == 0) {
        char b[3];
        for (unsigned k = 0; k < nh->n_descsz; ++k) {
          std::snprintf(b, sizeof(b), "%02x", (unsigned char)desc[k]);
          *static_cast<std::string*>(data) += b;
        }
        return 1;
      }
      p = next;
    }
  }
  return 1;
}
#endif

// Build id of this engine binary, as hex. Empty (= store disabled) if there is none.
std::string engine_build_id() {
#ifdef __ANDROID__
  static const std::string id = [] { std::string out; dl_iterate_phdr(find_own_build_id, &out); return out; }();
  return id;
#else
  return "";
#endif
}

std::string prop(const char* name) {
#ifdef __ANDROID__
  char v[PROP_VALUE_MAX] = {0};
  __system_property_get(name, v);
  return v;
#else
  (void)name;
  return "";
#endif
}

std::string device_str(cl_device_id dev, cl_device_info what) {
  char b[1024] = {0};
  if (clGetDeviceInfo(dev, what, sizeof(b) - 1, b, nullptr) != CL_SUCCESS) return "";
  return b;
}

bool enabled() {
  static const bool on = [] { const char* e = std::getenv("NNOPT_SELFCHECK_CACHE"); return !(e && e[0] == '0'); }();
  return on;
}

// The complete expected file content, or "" when some part of the identity is unknown.
std::string record(cl_command_queue queue, const std::string& check, cl_program prog) {
  if (!enabled() || g_model.empty()) return "";
  const std::string prog_id = OpenCLContext::cached_program_identity(prog);
  const std::string build = engine_build_id();
  cl_device_id dev = nullptr;
  if (prog_id.empty() || build.empty() ||
      clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(dev), &dev, nullptr) != CL_SUCCESS || !dev) return "";
  const std::string name = device_str(dev, CL_DEVICE_NAME), drv = device_str(dev, CL_DRIVER_VERSION);
  if (name.empty() || drv.empty()) return "";
  std::string r = "nnopt-selfcheck 1\n";
  r += "check " + check + "\n";
  r += "gpu " + name + " | " + device_str(dev, CL_DEVICE_VENDOR) + " | " + device_str(dev, CL_DEVICE_VERSION) + "\n";
  r += "driver " + drv + "\n";
  r += "os " + prop("ro.build.fingerprint") + " | " + prop("ro.vendor.build.fingerprint") + "\n";
  r += "engine " + build + "\n";
  r += "kernel " + prog_id + "\n";
  r += "model " + g_model + "\n";
  r += "result pass\n";
  return r;
}

// One file per (check, model): a new engine, driver or kernel overwrites it instead of piling up.
std::string path_for(const std::string& check) {
  char b[96];
  std::snprintf(b, sizeof(b), "%s/%s%016llx.txt", kDir, kPrefix,
                (unsigned long long)nnopt_fnv1a64(check + "|" + g_model));
  return b;
}

}  // namespace

void nnopt_selfcheck_set_model(const std::string& identity) { g_model = identity; }

bool nnopt_selfcheck_passed(cl_command_queue queue, const std::string& check, cl_program prog) {
  const std::string want = record(queue, check, prog);
  if (want.empty()) return false;
  std::ifstream f(path_for(check), std::ios::binary);
  if (!f.is_open()) return false;
  const std::string got((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  const bool ok = got == want;
  std::fprintf(stderr, "NNOPT_SELFCHECK: %s: %s\n", check.c_str(),
               ok ? "passed earlier on this device, not repeated" : "stored result is outdated or damaged, checking again");
  return ok;
}

void nnopt_selfcheck_store_pass(cl_command_queue queue, const std::string& check, cl_program prog) {
  const std::string r = record(queue, check, prog);
  if (r.empty()) return;
  const std::string path = path_for(check), tmp = path + ".tmp";
  bool ok = false;
  if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
    ok = std::fwrite(r.data(), 1, r.size(), f) == r.size();
    ok = std::fclose(f) == 0 && ok;
  }
  if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) ::unlink(tmp.c_str());
}

void nnopt_selfcheck_invalidate_all() {
  DIR* d = ::opendir(kDir);
  if (!d) return;
  while (dirent* e = ::readdir(d)) {
    if (std::strncmp(e->d_name, kPrefix, std::strlen(kPrefix)) == 0)
      ::unlink((std::string(kDir) + "/" + e->d_name).c_str());
  }
  ::closedir(d);
}
