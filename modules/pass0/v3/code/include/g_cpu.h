#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct GContext GContext;
typedef struct {
    double score, ncc, overlap, mard, mae;
    int span_x, span_y;
} GStats;
typedef struct {
    double matrix[6]; /* row-major F0 -> F1, mip4 pixel centres */
    int valid, candidate_count, ecc_attempts, ecc_successes;
    GStats stats;
    double coarse_ms, ncc_ms, ecc_ms, total_ms;
} GResult;

/* One context per concurrently executing stream. CPU-only, no global thread changes.
   optimized=1 reuses static geometry and target spectra; same candidate/iteration budgets. */
GContext* g_create(int optimized);
/* Same algorithm/candidates; choose 1..4 bounded workers including the caller.
   Allocate once on the intended stream thread. No affinity/priority edits. */
GContext* g_create_bounded(int optimized, int workers);
void g_destroy(GContext* ctx);
/* Floats [0,1], equally sized, width/height>=16. Stride in bytes, inputs unmodified.
   Returns 0 success, -1 invalid input, -2 internal error. valid=false retains diagnostic G. */
int g_estimate(GContext* ctx, const float* a, size_t stride_a,
               const float* b, size_t stride_b, int width, int height,
               int enable_ecc, GResult* out);
/* Experimental bounded proposal pipeline, always ECC-free. Same inputs/units.
   Old g_estimate remains available. Do not assume equivalent candidate counts.
   coarse_ms=preprocessing/phase/translation, ncc_ms=sparse geometry, ecc_ms=0.
   The third stage includes frequency recovery, full-mask ranking and refinement. */
int g_estimate_bounded(GContext* ctx, const float* a, size_t stride_a,
                      const float* b, size_t stride_b, int width, int height,
                      GResult* out);
/* Last bounded call's proposal, sparse geometry, recovery/ranking/refinement ms. */
int g_bounded_stage_times(const GContext* ctx, double out_ms[3]);
/* Exclusive caller wall time, including worker wait. Last bounded call only;
   skipped recovery stages include their branch/bookkeeping cost. Early
   no-motion calls leave unused stages zero. Returns count (10); copies only when
   capacity is sufficient. No change to GResult's existing ABI.
   0=input/geometry/identity; 1=phase hypotheses+features; 2=translation search;
   3=sparse geometry; 4=initial full scoring; 5=frequency recovery;
   6=recovery ranking; 7=robust refinement; 8=descriptor rescue;
   9=final selection/validation. Serialization is outside estimator timing. */
int g_bounded_detail_times(const GContext* ctx, double* out_ms, size_t capacity);
/* Workload hint integration: call on the estimator's calling thread. Returns
   required count (caller + persistent bounded workers); copies only if capacity
   is sufficient. IDs must not outlive context/threads. No scheduling changes. */
int g_bounded_thread_ids(const GContext* ctx, int* out, size_t capacity);
const char* g_last_error(const GContext* ctx);
/* Full candidates/ECC diagnostics from last successful call, not part of timed compute.
   Pointer valid until next call. No filesystem I/O is performed by library. */
const char* g_diagnostics_json(GContext* ctx);
/* Copies last call's fixed background mask as 0/255 bytes; does not allocate. */
int g_copy_background_mask(const GContext* ctx, unsigned char* out, size_t stride_bytes);
/* Optional dense global background field, interleaved dx,dy in same pixel units. */
int g_dense_field(const double matrix[6], int width, int height,
                  float* out_xy, size_t stride_bytes);
/* Pass1 handoff, not a local-flow measurement. Both frames must share the same
   source dimensions and destination dimensions. Resizing must follow pixel-
   centre area/linear semantics, not align_corners. No allocation or image scan.
   Return 1: usable global prior, 0: image gate rejected, -1: invalid arguments
   or matrix. On 0/-1, output matrices are NaN (never a valid zero-motion prior).
   Derived reverse is the algebraic inverse, NOT independently measured flow.
   Pass1 must still check local 5x5 MAD, visibility, boundaries and its own masks.
   The fixed Pass0 background mask is not a complete HUD or local-validity mask. */
typedef struct {
    double forward[6], derived_reverse[6];
    int usable, width, height;
} GPass1Prior;
int g_prepare_pass1_prior(const GResult* result,
                         int source_width, int source_height,
                         int pass1_width, int pass1_height, GPass1Prior* out);
#ifdef __cplusplus
}
#endif
