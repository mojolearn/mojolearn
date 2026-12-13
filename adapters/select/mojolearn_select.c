/* SPDX-License-Identifier: Apache-2.0
 *
 * adapters/select/mojolearn_select.c -- WHICH CORE LIBRARY AN ADAPTER LOADS (lane old-python-release, 2026-12-08).
 *
 * THE ONE PLACE THE CHOICE IS MADE, for all ten adapters (tools/ops/adapter_templates/plan.py COLUMN_CHOICE names this
 * file and its words). An installed Mojolearn holds one core library per column and mode in one directory, listed in
 * that directory's columns.json (written by tools/ops/capi_wheel.py `columns`, which tools/ops/capi_build.sh and the
 * release's packer call). The rule, in order:
 *
 *   1. AN EXPLICIT CHOICE WINS: the name the caller passes (the adapter's argument, else MOJOLEARN_LIB_NAME), e.g.
 *      mojolearn_core_sm_89_fast. It must be a library of columns.json; otherwise an error naming the installed ones.
 *   2. ELSE THE INSTALLED GPU LIBRARY OF THE ASKED MODE WHOSE DEVICE IS PRESENT (the mode: MOJOLEARN_NUMERIC_MODE,
 *      identical when unset; MOJOLEARN_VENDOR=cuda|hip|metal limits it to that vendor, =cpu skips it), in this order:
 *        cuda   the library built for the device's compute capability (sm_<major><minor>), else the PTX library
 *               (sm_80) when the device's capability is 8.0 or newer
 *        hip    the library built for the device's architecture (gfx<...> of the kernel driver's topology)
 *        metal  on Apple silicon
 *   3. ELSE THE CPU LIBRARY (mojolearn_core).
 *   4. ELSE AN ERROR: a GPU library is installed, its device is absent, and no CPU library is installed.
 *
 * THE PROBES ask the OS or the driver only, and load no Mojolearn code: NVIDIA through the driver's own library
 * (libcuda.so.1: cuInit, cuDeviceGetCount, cuDeviceGetAttribute of the compute capability), AMD through the kernel
 * driver's topology files (/sys/class/kfd/kfd/topology/nodes/<n>/properties, gfx_target_version), Apple by the build
 * (arm64 macOS has a Metal GPU). Nothing else is computed: the adapters call this and open what it answers.
 *
 * TWO FORMS from this one file:
 *   a shared library (libmojolearn_select.so / .dylib, shipped beside the core libraries) for the adapters that open
 *   the core at run time (Python, Julia, MATLAB, Lean):
 *     int64_t mojolearn_select_library(const char *libdir, const char *explicit_name, char *out, int64_t cap)
 *       0: `out` holds the library name (mojolearn_core or mojolearn_core_<target>_<mode>);
 *       1: `out` holds the error text (the rule above, the installed libraries, what was probed)
 *   a program (built with -DMOJOLEARN_SELECT_MAIN) for the adapters that link the core when they are built (R
 *   configure, Rust build.rs, Go's environment script, C++'s CMake):
 *     mojolearn_select <libdir> [explicit name]   prints the name and exits 0, or prints the error and exits 1
 *   The explicit name may also come from MOJOLEARN_LIB_NAME in both forms (an empty argument reads it).
 *
 * Build: cc -O2 -shared -fPIC -o libmojolearn_select.so mojolearn_select.c -ldl   (macOS: -dynamiclib, .dylib)
 *        cc -O2 -DMOJOLEARN_SELECT_MAIN -o mojolearn_select mojolearn_select.c -ldl
 */
#include <dirent.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SEL_MAX 32
#define SEL_TEXT 128

typedef struct {
    char library[SEL_TEXT]; /* mojolearn_core or mojolearn_core_<target>_<mode> */
    char target[SEL_TEXT];  /* host, sm_80, sm_89, gfx942, metal */
    char vendor[SEL_TEXT];  /* cpu, cuda, hip, metal */
    char mode[SEL_TEXT];    /* identical, fast */
} sel_column;

/* one field of one columns.json line ("key": "value"): the writer puts each column on its own line */
static int sel_field(const char *line, const char *key, char *dst) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\": \"", key);
    const char *p = strstr(line, pat);
    if (!p) return 0;
    p += strlen(pat);
    const char *e = strchr(p, '"');
    if (!e || (size_t)(e - p) >= SEL_TEXT) return 0;
    memcpy(dst, p, (size_t)(e - p));
    dst[e - p] = 0;
    return 1;
}

/* the columns of <libdir>/columns.json whose library file exists in libdir */
static int sel_read(const char *libdir, sel_column *cols, char *err, size_t cap) {
    char path[4096], line[4096];
    snprintf(path, sizeof path, "%s/columns.json", libdir);
    FILE *f = fopen(path, "r");
    if (!f) {
        snprintf(err, cap, "no columns.json in %s (tools/ops/capi_wheel.py columns writes it; tools/ops/capi_build.sh "
                 "and the released packages carry it)", libdir);
        return -1;
    }
    int n = 0;
    while (n < SEL_MAX && fgets(line, sizeof line, f)) {
        sel_column c;
        char file[SEL_TEXT];
        if (!sel_field(line, "library", c.library) || !sel_field(line, "file", file) ||
            !sel_field(line, "target", c.target) || !sel_field(line, "vendor", c.vendor) ||
            !sel_field(line, "numeric_mode", c.mode))
            continue;
        snprintf(path, sizeof path, "%s/%s", libdir, file);
        FILE *g = fopen(path, "rb");
        if (!g) continue; /* listed but not installed (a vendor package not installed) */
        fclose(g);
        cols[n++] = c;
    }
    fclose(f);
    return n;
}

/* ---- the probes */

/* NVIDIA: the compute capability of device 0 as major*10+minor, 0 when there is none */
static int sel_cuda_capability(char *seen, size_t cap) {
#if defined(__linux__)
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) { snprintf(seen, cap, "cuda: no driver (libcuda.so.1)"); return 0; }
    typedef int (*init_t)(unsigned);
    typedef int (*count_t)(int *);
    typedef int (*get_t)(int *, int);
    typedef int (*attr_t)(int *, int, int);
    init_t init = (init_t)dlsym(h, "cuInit");
    count_t count = (count_t)dlsym(h, "cuDeviceGetCount");
    get_t get = (get_t)dlsym(h, "cuDeviceGet");
    attr_t attr = (attr_t)dlsym(h, "cuDeviceGetAttribute");
    int n = 0, dev = 0, major = 0, minor = 0, cc = 0;
    if (init && count && get && attr && init(0) == 0 && count(&n) == 0 && n > 0 && get(&dev, 0) == 0 &&
        attr(&major, 75, dev) == 0 && attr(&minor, 76, dev) == 0) /* COMPUTE_CAPABILITY_MAJOR / _MINOR */
        cc = major * 10 + minor;
    snprintf(seen, cap, cc ? "cuda: %d device(s), compute capability %d.%d" : "cuda: driver present, no device",
             n, major, minor);
    dlclose(h);
    return cc;
#else
    snprintf(seen, cap, "cuda: not on this OS");
    return 0;
#endif
}

/* AMD: the gfx name of the first GPU node of the kernel driver's topology ("" when none) */
static void sel_hip_arch(char *arch, size_t acap, char *seen, size_t cap) {
    arch[0] = 0;
#if defined(__linux__)
    const char *root = "/sys/class/kfd/kfd/topology/nodes";
    DIR *d = opendir(root);
    if (!d) { snprintf(seen, cap, "hip: no kernel driver topology (%s)", root); return; }
    struct dirent *e;
    while ((e = readdir(d)) && !arch[0]) {
        if (e->d_name[0] == '.') continue;
        char path[512], line[256];
        snprintf(path, sizeof path, "%s/%s/properties", root, e->d_name);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        while (fgets(line, sizeof line, f)) {
            long v = 0;
            if (sscanf(line, "gfx_target_version %ld", &v) == 1 && v > 0) {
                /* e.g. 90402 -> gfx942, 90010 -> gfx90a: major, minor, stepping (hex) */
                snprintf(arch, acap, "gfx%ld%ld%lx", v / 10000, (v / 100) % 100, v % 100);
                break;
            }
        }
        fclose(f);
    }
    closedir(d);
    snprintf(seen, cap, arch[0] ? "hip: device %s" : "hip: driver present, no GPU node", arch);
#else
    snprintf(seen, cap, "hip: not on this OS");
#endif
}

static int sel_metal(char *seen, size_t cap) {
#if defined(__APPLE__) && defined(__aarch64__)
    snprintf(seen, cap, "metal: Apple silicon");
    return 1;
#else
    snprintf(seen, cap, "metal: not Apple silicon");
    return 0;
#endif
}

static void sel_list(const sel_column *cols, int n, char *dst, size_t cap) {
    dst[0] = 0;
    for (int i = 0; i < n; i++) {
        size_t used = strlen(dst);
        snprintf(dst + used, cap - used, "%s%s", i ? ", " : "", cols[i].library);
    }
    if (!n) snprintf(dst, cap, "none");
}

static int64_t sel_choose(const char *libdir, const char *explicit_name, char *out, int64_t cap) {
    sel_column cols[SEL_MAX];
    char err[1024], have[2048];
    size_t c = (size_t)cap;
    if (!out || cap <= 0) return 1;
    out[0] = 0;
    int n = sel_read(libdir, cols, err, sizeof err);
    if (n < 0) { snprintf(out, c, "%s", err); return 1; }
    sel_list(cols, n, have, sizeof have);
    if (!explicit_name || !explicit_name[0]) explicit_name = getenv("MOJOLEARN_LIB_NAME");
    /* 1. an explicit choice wins */
    if (explicit_name && explicit_name[0]) {
        for (int i = 0; i < n; i++)
            if (strcmp(cols[i].library, explicit_name) == 0) { snprintf(out, c, "%s", explicit_name); return 0; }
        snprintf(out, c, "mojolearn: the library %s (chosen by MOJOLEARN_LIB_NAME or the caller) is not installed in "
                 "%s; installed: %s", explicit_name, libdir, have);
        return 1;
    }
    /* THE PROCESS WORDS (lane lost-mechanisms, 2026-12-09: the old package's MOJOLEARN_NUMERIC_MODE and
     * MOJOLEARN_VENDOR, read by its _backend at import, went with it; README, the verify smoke's units and its CPU
     * side still set them). MOJOLEARN_NUMERIC_MODE=identical|fast picks the mode of the GPU library rule 2 takes
     * (the CPU library is identical only, so `fast` with no fast GPU library of a present device is an error, as the
     * old CPU-only install refused it); MOJOLEARN_VENDOR=cpu|cuda|hip|metal limits rule 2 to that vendor (cpu: no
     * GPU library). Unset: identical, every vendor, as before. */
    const char *want_mode = getenv("MOJOLEARN_NUMERIC_MODE");
    const char *want_vendor = getenv("MOJOLEARN_VENDOR");
    if (!want_mode || !want_mode[0]) want_mode = "identical";
    if (strcmp(want_mode, "identical") && strcmp(want_mode, "fast")) {
        snprintf(out, c, "mojolearn: MOJOLEARN_NUMERIC_MODE is 'identical' or 'fast', not '%s'", want_mode);
        return 1;
    }
    if (want_vendor && !want_vendor[0]) want_vendor = NULL;
    if (want_vendor && strcmp(want_vendor, "cpu") && strcmp(want_vendor, "cuda") && strcmp(want_vendor, "hip")
        && strcmp(want_vendor, "metal")) {
        snprintf(out, c, "mojolearn: MOJOLEARN_VENDOR is cpu, cuda, hip or metal, not '%s'", want_vendor);
        return 1;
    }
#define SEL_VENDOR_OK(v) (!want_vendor || !strcmp(want_vendor, (v)))
    /* 2. the installed GPU library of the asked mode (identical by default) whose device is present */
    char cuda_seen[160], hip_seen[160], metal_seen[64], arch[32];
    int cc = 0, any_cuda = 0, any_hip = 0, any_metal = 0, any_gpu = 0;
    for (int i = 0; i < n; i++) {
        if (strcmp(cols[i].mode, want_mode) != 0) continue;
        any_cuda |= strcmp(cols[i].vendor, "cuda") == 0;
        any_hip |= strcmp(cols[i].vendor, "hip") == 0;
        any_metal |= strcmp(cols[i].vendor, "metal") == 0;
    }
    any_cuda = any_cuda && SEL_VENDOR_OK("cuda");
    any_hip = any_hip && SEL_VENDOR_OK("hip");
    any_metal = any_metal && SEL_VENDOR_OK("metal");
    any_gpu = any_cuda || any_hip || any_metal;
    snprintf(cuda_seen, sizeof cuda_seen, "cuda: not probed (no NVIDIA library installed)");
    snprintf(hip_seen, sizeof hip_seen, "hip: not probed (no AMD library installed)");
    snprintf(metal_seen, sizeof metal_seen, "metal: not probed (no Metal library installed)");
    if (any_cuda && (cc = sel_cuda_capability(cuda_seen, sizeof cuda_seen)) > 0) {
        char native[32];
        snprintf(native, sizeof native, "sm_%d", cc);
        for (int i = 0; i < n; i++)
            if (!strcmp(cols[i].mode, want_mode) && !strcmp(cols[i].target, native)) {
                snprintf(out, c, "%s", cols[i].library); return 0; }
        if (cc >= 80)
            for (int i = 0; i < n; i++)
                if (!strcmp(cols[i].mode, want_mode) && !strcmp(cols[i].target, "sm_80")) {
                    snprintf(out, c, "%s", cols[i].library); return 0; }
    }
    if (any_hip) {
        sel_hip_arch(arch, sizeof arch, hip_seen, sizeof hip_seen);
        for (int i = 0; arch[0] && i < n; i++)
            if (!strcmp(cols[i].mode, want_mode) && !strcmp(cols[i].target, arch)) {
                snprintf(out, c, "%s", cols[i].library); return 0; }
    }
    if (any_metal && sel_metal(metal_seen, sizeof metal_seen))
        for (int i = 0; i < n; i++)
            if (!strcmp(cols[i].mode, want_mode) && !strcmp(cols[i].vendor, "metal")) {
                snprintf(out, c, "%s", cols[i].library); return 0; }
    /* 3. the CPU library (identical only: a `fast` request no GPU library answered is refused by name) */
    if (!strcmp(want_mode, "fast")) {
        snprintf(out, c, "mojolearn: MOJOLEARN_NUMERIC_MODE=fast, but no installed `fast` GPU library%s%s has its "
                 "device here (the CPU library is identical only); probed: %s; %s; %s; installed: %s",
                 want_vendor ? " of MOJOLEARN_VENDOR=" : "", want_vendor ? want_vendor : "", cuda_seen, hip_seen,
                 metal_seen, have);
        return 1;
    }
    for (int i = 0; i < n; i++)
        if (!strcmp(cols[i].vendor, "cpu")) { snprintf(out, c, "%s", cols[i].library); return 0; }
    /* 4. nothing this machine can run */
    snprintf(out, c, "mojolearn: %s in %s, but %s and no CPU library (mojolearn_core) is installed; probed: %s; %s; %s. "
             "Install the CPU library (on Linux: pip install mojolearn-core) or run on the device the library is for",
             any_gpu ? "GPU libraries are installed" : "no library is installed", libdir,
             any_gpu ? "no installed GPU library's device is present" : "nothing can run", cuda_seen, hip_seen,
             metal_seen);
    (void)have;
    return 1;
}

/* THE PROCESS SETUP BEFORE THE CORE IS OPENED (audit of lane lost-mechanisms, 2026-12-09). The old Python package set
 * MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=1 GiB (os.environ.setdefault, Linux with /dev/kfd) first in select(),
 * BEFORE any compiled module or Mojo runtime library was loaded (e8b04101e1^:bindings/mojolearn/_backend.py:2196,
 * 2319): MAX's default reserves 90 % of free VRAM per process (a fresh process 5.9 s instead of 0.78 s; a second
 * process on the GPU segfaulted in libamdhip64). Every adapter that opens the core at run time asks this file which
 * library to open before it opens the runtime and the core (Python, Julia, MATLAB, Lean), so this is the one place
 * that keeps the old order: when the answer is an AMD library and the caller has not set the variable, set it here.
 * The core's handshake (core/process_setup.mojo) only checks it afterwards and says so when it was missing. */
static void sel_process_setup(const char *libdir, const char *name) {
    sel_column cols[SEL_MAX];
    char err[256];
    int n = sel_read(libdir, cols, err, sizeof err);
    for (int i = 0; i < n; i++)
        if (!strcmp(cols[i].library, name) && !strcmp(cols[i].vendor, "hip")) {
            setenv("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE", "1073741824", 0); /* 1 << 30; the caller's wins */
            return;
        }
}

int64_t mojolearn_select_library(const char *libdir, const char *explicit_name, char *out, int64_t cap) {
    int64_t rc = sel_choose(libdir, explicit_name, out, cap);
    if (rc == 0) sel_process_setup(libdir, out);
    return rc;
}

#ifdef MOJOLEARN_SELECT_MAIN
int main(int argc, char **argv) {
    char out[4096];
    if (argc < 2) {
        fprintf(stderr, "usage: mojolearn_select <libdir> [explicit library name]\n");
        return 2;
    }
    int64_t rc = mojolearn_select_library(argv[1], argc > 2 ? argv[2] : NULL, out, sizeof out);
    fprintf(rc ? stderr : stdout, "%s\n", out);
    return rc ? 1 : 0;
}
#endif
