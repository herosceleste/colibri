/* Optional next-layer I/O hints compiled by coli nesm. The decode thread
 * owns this table. No weights, router decisions or cache slots are mutated. */
#ifndef COLI_NESM_PLAN_H
#define COLI_NESM_PLAN_H
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#define NESM_MAX_HINTS 4
typedef struct {
    uint16_t ids[NESM_MAX_HINTS];
    unsigned n;
} NesmHints;

typedef struct {
    unsigned tried, useful, cooldown;
} NesmBudget;

typedef struct {
    int layers, experts, next;
    NesmHints *rows, previous;
    NesmBudget *budget;
    unsigned long long issued, scored, hits, paused;
} NesmPlan;

static NesmPlan *nesm_plan;

static void nesm_free(NesmPlan *p) {
    if (!p) return;
    free(p->rows);
    free(p->budget);
    free(p);
}

/* Parse small, unsigned decimal fields without scanf overflow or truncation. */
static int nesm_number(char **cursor, int max) {
    char *s = *cursor;
    while (*s == ' ') s++;
    if (*s < '0' || *s > '9') return -1;
    int x = 0;
    do {
        x = x * 10 + (*s++ - '0');
        if (x > max) return -1;
    } while (*s >= '0' && *s <= '9');
    if (*s != ' ' && *s != '\n') return -1;
    *cursor = s;
    return x;
}

static NesmPlan *nesm_read(FILE *f, const char *engine, int layers, int experts) {
    if (layers < 2 || layers > 256 || experts < 1 || experts > 1024) return NULL;
    char line[128], prefix[96];
    int len = snprintf(prefix, sizeof prefix, "NESM1 %s %d %d ", engine, layers, experts);
    if (len < 0 || (size_t)len >= sizeof prefix || !fgets(line, sizeof line, f) ||
        strncmp(line, prefix, (size_t)len)) return NULL;
    char *s = line + len;
    int limit = nesm_number(&s, NESM_MAX_HINTS);
    int count = nesm_number(&s, (layers - 1) * experts);
    if (limit < 1 || count < 1 || strcmp(s, "\n")) return NULL;
    NesmPlan *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->layers = layers;
    p->experts = experts;
    p->next = -1;
    p->rows = calloc((size_t)layers * experts, sizeof *p->rows);
    p->budget = calloc((size_t)layers, sizeof *p->budget);
    if (!p->rows || !p->budget) goto bad;
    for (int i = 0; i < count; i++) {
        if (!fgets(line, sizeof line, f)) goto bad;
        s = line;
        int layer = nesm_number(&s, layers - 2);
        int src = nesm_number(&s, experts - 1);
        int n = nesm_number(&s, limit);
        if (layer < 0 || src < 0 || n < 1) goto bad;
        NesmHints *h = &p->rows[layer * experts + src];
        if (h->n) goto bad;
        for (int j = 0; j < n; j++) {
            int id = nesm_number(&s, experts - 1);
            if (id < 0) goto bad;
            for (int k = 0; k < j; k++) if (h->ids[k] == id) goto bad;
            h->ids[j] = (uint16_t)id;
        }
        if (strcmp(s, "\n")) goto bad;
        h->n = (unsigned)n;
    }
    if (fgetc(f) == EOF && !ferror(f)) return p;
bad:
    nesm_free(p);
    return NULL;
}

static void nesm_finish(void) {
    NesmPlan *p = nesm_plan;
    if (!p) return;
    fprintf(stderr, "[NESM] hints=%llu scored=%llu selected=%llu paused=%llu\n",
            p->issued, p->scored, p->hits, p->paused);
    nesm_free(p);
    nesm_plan = NULL;
}

static void nesm_start(const char *path, const char *engine, int layers, int experts) {
    if (!path || !*path || nesm_plan) return;
    FILE *f = fopen(path, "r");
    if (f) {
        nesm_plan = nesm_read(f, engine, layers, experts);
        fclose(f);
    }
    if (!nesm_plan) {
        fprintf(stderr, "[NESM] unreadable, invalid or incompatible plan for %s %d %d; disabled\n",
                engine, layers, experts);
        return;
    }
    atexit(nesm_finish);
    fprintf(stderr, "[NESM] %s: next-layer hints enabled\n", engine);
}

/* First score the previous prediction against the actual top-k. Pause a
 * source layer for 16 visits after a window with less than 25% precision.
 * A hit here is a selected ID, not a measured disk read or cache hit. */
static int nesm_step(NesmPlan *p, int layer, const int *ids, int k, int eligible,
                     int out[NESM_MAX_HINTS]) {
    if (!ids || k < 1 || layer < 0 || layer >= p->layers) {
        p->next = -1;
        return 0;
    }
    if (layer > 0 && p->next == layer) {
        NesmBudget *b = &p->budget[layer - 1];
        for (unsigned j = 0; j < p->previous.n; j++) {
            b->tried++;
            p->scored++;
            for (int i = 0; i < k; i++) if (p->previous.ids[j] == ids[i]) {
                b->useful++;
                p->hits++;
                break;
            }
        }
        if (b->tried >= 32) {
            if (4 * b->useful < b->tried) b->cooldown = 16;
            b->tried = b->useful = 0;
        }
    }
    p->next = -1;
    if (!eligible || layer + 1 >= p->layers || ids[0] < 0 || ids[0] >= p->experts) return 0;
    if (p->budget[layer].cooldown) {
        p->budget[layer].cooldown--;
        p->paused++;
        return 0;
    }
    NesmHints h = p->rows[layer * p->experts + ids[0]];
    if (!h.n) return 0;
    p->previous = h;
    p->next = layer + 1;
    p->issued += h.n;
    for (unsigned j = 0; j < h.n; j++) out[j] = h.ids[j];
    return (int)h.n;
}
#endif
