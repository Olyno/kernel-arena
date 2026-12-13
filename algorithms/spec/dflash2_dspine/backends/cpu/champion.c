#include <stddef.h>
#include <math.h>
#include <stdint.h>

/* C99 Champion: Speculative hidden-state RMS + parent cosine probe (ref: engine/backend/cpu_backend.c). */
void dflash2_dspine_run(
    int rows,
    int dim,
    const float* hidden,
    const int32_t* parent_idx,
    float* out
) {
    for (int r = 0; r < rows; ++r) {
        const int pf = parent_idx[r];
        const float* cur = hidden + (size_t)r * dim;
        const float* ref = (pf >= 0 && pf < rows) ? (hidden + (size_t)pf * dim) : cur;
        double sc = 0.0, sr = 0.0, dt = 0.0;
        for (int i = 0; i < dim; ++i) {
            const double vc = (double)cur[i];
            const double vr = (double)ref[i];
            sc += vc * vc;
            sr += vr * vr;
            dt += vc * vr;
        }
        const float rms = (float)sqrt(sc / (double)dim);
        const double denom = sqrt(sc * sr);
        const float cos_sim = (denom > 1e-12) ? (float)(dt / denom) : 0.0f;
        out[r * 2 + 0] = rms;
        out[r * 2 + 1] = cos_sim;
    }
}
