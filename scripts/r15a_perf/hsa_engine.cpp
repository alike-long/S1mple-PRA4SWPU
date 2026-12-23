// Minimal direct HSA engine (bypasses libamdhip64). Loaded via ctypes; API is plain C.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <ctime>

#define MAXSYM 256
#define NAMELEN 96
#define KSLOTS 512
#define KSLOT_BYTES 128

static hsa_agent_t g_gpu;
static hsa_agent_t g_cpu;
static hsa_queue_t* g_q = nullptr;
static hsa_executable_t g_exec;
static hsa_amd_memory_pool_t g_vram;
static bool g_have_vram = false;
static hsa_amd_memory_pool_t g_fine;
static bool g_have_fine = false;
static hsa_amd_memory_pool_t g_karg;
static bool g_have_karg = false;
static unsigned char* g_kring = nullptr;
static uint64_t g_kcounter = 0;
static hsa_signal_t g_last_sig;
static bool g_pending = false;
static uint32_t g_qsize = 0;

static char g_names[MAXSYM][NAMELEN];
static uint64_t g_kobj[MAXSYM];
static uint32_t g_ksz[MAXSYM], g_gsz[MAXSYM], g_psz[MAXSYM];
static int g_nsym = 0;

static hsa_status_t cb_agent(hsa_agent_t agent, void* data) {
    hsa_device_type_t t = (hsa_device_type_t)0;
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &t) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if (t == HSA_DEVICE_TYPE_GPU && g_gpu.handle == 0) g_gpu = agent;
    if (t == HSA_DEVICE_TYPE_CPU && g_cpu.handle == 0) g_cpu = agent;
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t cb_pool(hsa_amd_memory_pool_t pool, void* data) {
    hsa_amd_segment_t seg = (hsa_amd_segment_t)0;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if (seg == HSA_AMD_SEGMENT_GLOBAL) {
        uint32_t flags = 0;
        if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
        if (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) { g_vram = pool; g_have_vram = true; }
        if (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) { g_fine = pool; g_have_fine = true; }
        if (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) { g_karg = pool; g_have_karg = true; }
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t cb_symbol(hsa_executable_t exec, hsa_executable_symbol_t sym, void* data) {
    if (g_nsym >= MAXSYM) return HSA_STATUS_SUCCESS;
    hsa_symbol_kind_t kind = (hsa_symbol_kind_t)0;
    if (hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &kind) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if (kind != HSA_SYMBOL_KIND_KERNEL) return HSA_STATUS_SUCCESS;
    uint32_t len = 0;
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH, &len);
    if (len == 0 || len >= NAMELEN) return HSA_STATUS_SUCCESS;
    char tmp[NAMELEN];
    memset(tmp, 0, sizeof(tmp));
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_NAME, tmp);
    uint64_t kobj = 0; uint32_t gsz = 0, psz = 0, ksz = 0;
    if (hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kobj) != HSA_STATUS_SUCCESS || kobj == 0) return HSA_STATUS_SUCCESS;
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &gsz);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &psz);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &ksz);
    memcpy(g_names[g_nsym], tmp, NAMELEN);
    g_kobj[g_nsym] = kobj; g_gsz[g_nsym] = gsz; g_psz[g_nsym] = psz; g_ksz[g_nsym] = ksz;
    g_nsym++;
    return HSA_STATUS_SUCCESS;
}

static void wait_last() {
    if (g_pending) {
        hsa_signal_wait_scacquire(g_last_sig, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
        hsa_signal_destroy(g_last_sig);
        g_pending = false;
    }
}

static double g_init_us[6] = {0,0,0,0,0,0};
static inline double now_us() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}
extern "C" const double* hs_init_timings() { return g_init_us; }

extern "C" int hs_init_v(int variant) {
    double t0 = now_us();
    if (hsa_init() != HSA_STATUS_SUCCESS) return 11;
    double t1 = now_us();
    if (hsa_iterate_agents(cb_agent, nullptr) != HSA_STATUS_SUCCESS || g_gpu.handle == 0) return 12;
    double t2 = now_us();
    hsa_amd_agent_iterate_memory_pools(g_gpu, cb_pool, nullptr);
    if (!g_have_vram) return 13;
    double t3 = now_us();
    void* ring = nullptr;
    hsa_amd_memory_pool_t rp;
    if (g_have_fine) rp = g_fine;
    else if (g_have_karg) rp = g_karg;
    else return 14;
    if (variant == 3) {
        ring = malloc((size_t)KSLOTS * KSLOT_BYTES);
        if (!ring) return 15;
    } else {
        if (hsa_amd_memory_pool_allocate(rp, (size_t)KSLOTS * KSLOT_BYTES, 0, &ring) != HSA_STATUS_SUCCESS || !ring) return 15;
    }
    g_kring = (unsigned char*)ring;
    memset(g_kring, 0, (size_t)KSLOTS * KSLOT_BYTES);
    double t4 = now_us();
    uint32_t qsize = (variant == 1 || variant == 2) ? 64 : 1024;
    hsa_agent_t qa = (variant == 2) ? g_cpu : g_gpu;
    if (variant == 2 && g_cpu.handle == 0) return 17;
    if (hsa_queue_create(qa, qsize, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &g_q) != HSA_STATUS_SUCCESS) return 16;
    g_qsize = g_q->size;
    double t5 = now_us();
    g_init_us[0] = t1 - t0; g_init_us[1] = t2 - t1; g_init_us[2] = t3 - t2;
    g_init_us[3] = t4 - t3; g_init_us[4] = t5 - t4; g_init_us[5] = t5 - t0;
    return 0;
}

extern "C" int hs_init() { return hs_init_v(0); }

extern "C" int hs_load(const unsigned char* code, unsigned long long size) {
    hsa_code_object_reader_t reader;
    if (hsa_code_object_reader_create_from_memory(code, (size_t)size, &reader) != HSA_STATUS_SUCCESS) return 21;
    if (hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_ZERO, nullptr, &g_exec) != HSA_STATUS_SUCCESS) return 22;
    if (hsa_executable_load_agent_code_object(g_exec, g_gpu, reader, nullptr, nullptr) != HSA_STATUS_SUCCESS) return 23;
    if (hsa_executable_freeze(g_exec, nullptr) != HSA_STATUS_SUCCESS) return 24;
    hsa_code_object_reader_destroy(reader);
    hsa_executable_iterate_symbols(g_exec, cb_symbol, nullptr);
    return 0;
}

extern "C" int hs_symbol_count() { return g_nsym; }

extern "C" int hs_symbol_names(char* buf, int buflen) {
    int pos = 0;
    for (int i = 0; i < g_nsym; ++i) {
        int n = (int)strlen(g_names[i]);
        if (pos + n + 2 >= buflen) break;
        memcpy(buf + pos, g_names[i], n); pos += n; buf[pos++] = '\n';
    }
    if (pos < buflen) buf[pos] = 0; else buf[buflen - 1] = 0;
    return pos;
}

extern "C" int hs_get_kernel(const char* name, unsigned long long* kobj, unsigned int* ksz,
                             unsigned int* gsz, unsigned int* psz) {
    size_t nl = strlen(name);
    for (int i = 0; i < g_nsym; ++i) {
        bool match = (strcmp(g_names[i], name) == 0);
        if (!match && strncmp(g_names[i], name, nl) == 0) {
            char c = g_names[i][nl];
            if (c == '.' || c == '@' || c == '\0') match = true;
        }
        if (match) {
            if (kobj) *kobj = g_kobj[i];
            if (ksz) *ksz = g_ksz[i];
            if (gsz) *gsz = g_gsz[i];
            if (psz) *psz = g_psz[i];
            return 0;
        }
    }
    return 31;
}

extern "C" int hs_malloc(unsigned long long nbytes, unsigned long long* out) {
    if (nbytes < 16) nbytes = 16;
    void* p = nullptr;
    if (hsa_amd_memory_pool_allocate(g_vram, (size_t)nbytes, 0, &p) != HSA_STATUS_SUCCESS || !p) return 41;
    *out = (unsigned long long)(uintptr_t)p;
    return 0;
}

extern "C" void hs_free(unsigned long long ptr) {
    if (ptr) hsa_amd_memory_pool_free((void*)(uintptr_t)ptr);
}

extern "C" int hs_h2d(unsigned long long dst, const void* src, unsigned long long n) {
    hsa_status_t st = hsa_memory_copy((void*)(uintptr_t)dst, src, (size_t)n);
    return st == HSA_STATUS_SUCCESS ? 0 : 51;
}

// variant 0: hsa_memory_copy pageable (baseline); 1: lock+copy+unlock;
// 2: hsa_amd_memory_async_copy on the HW queue (pageable); 3: lock+async+unlock.
// t_out[0]=lock ms, [1]=copy ms, [2]=unlock ms, [3]=total ms. Returns 0 on success.
extern "C" int hs_lock(const void* src, unsigned long long n) {
    void* h = nullptr;
    return hsa_amd_memory_lock((void*)src, (size_t)n, &g_gpu, 1, &h) == HSA_STATUS_SUCCESS ? 0 : 56;
}
extern "C" int hs_unlock(const void* src) {
    return hsa_amd_memory_unlock((void*)src) == HSA_STATUS_SUCCESS ? 0 : 57;
}
extern "C" int hs_h2d_v(unsigned long long dst, const void* src, unsigned long long n, int variant, double* t_out) {
    // variant 4: caller already locked src with hs_lock; plain copy only.
    if (variant == 4) variant = 0;
    double t0 = now_us(), t1 = t0, t2 = t0;
    void* h = nullptr;
    if (variant == 1 || variant == 3) {
        if (hsa_amd_memory_lock((void*)src, (size_t)n, &g_gpu, 1, &h) != HSA_STATUS_SUCCESS) return 53;
    }
    t1 = now_us();
    hsa_status_t st;
    if (variant == 2 || variant == 3) {
        hsa_signal_t sig;
        if (hsa_signal_create(1, 0, nullptr, &sig) != HSA_STATUS_SUCCESS) return 54;
        st = hsa_amd_memory_async_copy((void*)(uintptr_t)dst, g_gpu, (void*)src, g_gpu, (size_t)n, 0, nullptr, sig);
        if (st == HSA_STATUS_SUCCESS) {
            while (hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_BLOCKED) != 0) { }
        }
        hsa_signal_destroy(sig);
    } else {
        st = hsa_memory_copy((void*)(uintptr_t)dst, src, (size_t)n);
    }
    t2 = now_us();
    if (h) hsa_amd_memory_unlock((void*)src);
    double t3 = now_us();
    if (t_out) { t_out[0] = (t1 - t0) / 1e3; t_out[1] = (t2 - t1) / 1e3; t_out[2] = (t3 - t2) / 1e3; t_out[3] = (t3 - t0) / 1e3; }
    return st == HSA_STATUS_SUCCESS ? 0 : 55;
}

extern "C" int hs_d2h(void* dst, unsigned long long src, unsigned long long n) {
    wait_last();
    hsa_status_t st = hsa_memory_copy(dst, (const void*)(uintptr_t)src, (size_t)n);
    return st == HSA_STATUS_SUCCESS ? 0 : 52;
}

extern "C" int hs_sync() {
    wait_last();
    return 0;
}

extern "C" int hs_launch(unsigned long long kobj, unsigned int gx, unsigned int gy, unsigned int gz,
                         unsigned int bx, unsigned int by, unsigned int bz,
                         unsigned int group_seg, unsigned int priv_seg,
                         const void* kargs, unsigned int ksize) {
    if (ksize > KSLOT_BYTES) return 60;
    uint64_t wi = hsa_queue_add_write_index_relaxed(g_q, 1);
    while (wi - hsa_queue_load_read_index_scacquire(g_q) >= g_q->size) { }
    uint32_t slot = (uint32_t)(wi & (g_q->size - 1));
    hsa_kernel_dispatch_packet_t* p = ((hsa_kernel_dispatch_packet_t*)g_q->base_address) + slot;
    unsigned char* kslot = g_kring + (size_t)(g_kcounter & (KSLOTS - 1)) * KSLOT_BYTES;
    g_kcounter++;
    memset(kslot, 0, KSLOT_BYTES);
    memcpy(kslot, kargs, ksize);
    memset(p, 0, sizeof(*p));
    p->setup = 3;
    p->workgroup_size_x = (uint16_t)bx; p->workgroup_size_y = (uint16_t)by; p->workgroup_size_z = (uint16_t)bz;
    // HIP gridDim = workgroup counts; HSA AQL grid_size = total work-items per dimension.
    p->grid_size_x = (uint32_t)((uint64_t)gx * bx);
    p->grid_size_y = (uint32_t)((uint64_t)gy * by);
    p->grid_size_z = (uint32_t)((uint64_t)gz * bz);
    p->private_segment_size = priv_seg;
    p->group_segment_size = group_seg;
    p->kernel_object = kobj;
    p->kernarg_address = (void*)kslot;
    hsa_signal_t sig;
    if (hsa_signal_create(1, 0, nullptr, &sig) != HSA_STATUS_SUCCESS) return 61;
    p->completion_signal = sig;
    uint16_t hdr = (uint16_t)((HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE)
        | (1u << HSA_PACKET_HEADER_BARRIER)
        | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)
        | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
    __atomic_store_n(&p->header, hdr, __ATOMIC_RELEASE);
    hsa_signal_store_relaxed(g_q->doorbell_signal, (hsa_signal_value_t)wi);
    g_last_sig = sig;
    g_pending = true;
    return 0;
}

extern "C" int hs_info(unsigned long long* out) {
    // out[0]=queue_size out[1]=have_vram out[2]=have_fine out[3]=have_karg out[4]=nsym
    if (out) { out[0] = g_qsize; out[1] = g_have_vram; out[2] = g_have_fine; out[3] = g_have_karg; out[4] = (unsigned long long)g_nsym; }
    return 0;
}