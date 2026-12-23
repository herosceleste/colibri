/* A missing name (e.g. a packed expert bank) yields no advice. Never
 * interpret a plan as a path or byte offset. st.h owns the tensor ranges. */
#ifndef COLI_NESM_SHARDS_H
#define COLI_NESM_SHARDS_H
#include "nesm_plan.h"

static void nesm_shard_hints(shards *store, int layer, const int *ids, int k,
                             const char *prefix, const char *format,
                             const char *const *parts, int n_parts) {
    int hints[NESM_MAX_HINTS];
    int n = nesm_step(nesm_plan, layer, ids, k, 1, hints);
    for (int i = 0; i < n; i++) {
        char base[512], name[640];
        int len = snprintf(base, sizeof base, format, prefix, layer + 1, hints[i]);
        if (len < 0 || (size_t)len >= sizeof base) continue;
        for (int j = 0; j < n_parts; j++) {
            snprintf(name, sizeof name, "%s.%s", base, parts[j]);
            st_prefetch(store, name);
        }
    }
}
#endif
