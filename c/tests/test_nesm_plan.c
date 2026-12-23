#include <assert.h>
#include "../nesm_plan.h"

static NesmPlan *read_text(const char *text) {
    FILE *f = tmpfile();
    assert(f);
    fputs(text, f);
    rewind(f);
    NesmPlan *plan = nesm_read(f, "qwen36", 3, 8);
    fclose(f);
    return plan;
}

int main(void) {
    const char *invalid[] = {
        "", "NESM1 glm53 3 8 1 1\n0 0 1 0\n",
        "NESM1 qwen36 3 7 1 1\n0 0 1 0\n",
        "NESM1 qwen36 3 8 5 1\n0 0 1 0\n",
        "NESM1 qwen36 3 8 1 1\n2 0 1 0\n",
        "NESM1 qwen36 3 8 1 1\n0 0 1 8\n",
        "NESM1 qwen36 3 8 1 1\n0 0 1 -1\n",
        "NESM1 qwen36 3 8 1 1\n0 0 2 4 5\n",
        "NESM1 qwen36 3 8 1 1\n0 0 1 2147483648\n",
        "NESM1 qwen36 3 8 2 1\n0 0 2 1 1\n",
        "NESM1 qwen36 3 8 1 2\n0 0 1 1\n0 0 1 2\n",
        "NESM1 qwen36 3 8 1 1\n0 0 1 1\nextra\n",
        "NESM1 qwen36 3 8 1 2\n0 0 1 1\n"
    };
    for (size_t i = 0; i < sizeof invalid / sizeof *invalid; i++) assert(!read_text(invalid[i]));
    nesm_start(NULL, "qwen36", 3, 8);
    assert(!nesm_plan);
    NesmPlan *p = read_text("NESM1 qwen36 3 8 2 1\n0 3 2 4 5\n");
    int src[] = {3, 2}, hit[] = {7, 4}, out[NESM_MAX_HINTS];
    assert(p);
    assert(!nesm_step(p, 0, src, 2, 0, out));
    assert(!nesm_step(p, 0, hit, 2, 1, out));
    assert(nesm_step(p, 0, src, 2, 1, out) == 2);
    assert(out[0] == 4 && out[1] == 5 && src[0] == 3 && src[1] == 2);
    assert(!nesm_step(p, 1, hit, 2, 1, out));
    assert(p->hits == 1 && p->scored == 2);
    for (int i = 0; i < 15; i++) {
        assert(nesm_step(p, 0, src, 2, 1, out) == 2);
        assert(!nesm_step(p, 1, src, 2, 1, out));
    }
    assert(p->issued == 32 && p->budget[0].cooldown == 16);
    for (int i = 0; i < 16; i++) assert(!nesm_step(p, 0, src, 2, 1, out));
    assert(p->paused == 16 && nesm_step(p, 0, src, 2, 1, out) == 2);
    assert(!nesm_step(p, 2, hit, 2, 1, out));
    assert(p->scored == 32);
    nesm_free(p);
    puts("NESM plan, scoring and cooldown OK");
    return 0;
}
