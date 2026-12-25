// Testbench: runs conv_engine on every test vector exported by quantize.py and
// checks the output byte for byte against the bit-exact Python reference.
//
// Usage:  tb_conv [path/to/testvectors]     (default: ./testvectors)

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "conv_engine.h"

template <typename V>
static bool load(const std::string &path, std::vector<V> &v) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { printf("  cannot open %s\n", path.c_str()); return false; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    v.resize(n / sizeof(V));
    size_t got = fread(v.data(), sizeof(V), v.size(), f);
    fclose(f);
    return got == v.size();
}

int main(int argc, char **argv) {
    std::string dir = argc > 1 ? argv[1] : "testvectors";
    FILE *lf = fopen((dir + "/list.txt").c_str(), "r");
    if (!lf) { printf("cannot open %s/list.txt\n", dir.c_str()); return 1; }

    int failed = 0, total = 0;
    char name[256];
    while (fscanf(lf, "%255s", name) == 1) {
        std::string d = dir + "/" + name + "/";
        int cinp, coutp, h, w, k, s, pad, ho, wo;
        FILE *mf = fopen((d + "meta.txt").c_str(), "r");
        if (!mf || fscanf(mf, "%d %d %d %d %d %d %d %d %d", &cinp, &coutp, &h, &w, &k, &s, &pad, &ho, &wo) != 9) {
            printf("%s: bad meta.txt\n", name); return 1;
        }
        fclose(mf);
        std::vector<int8_t> in, wg, lut, ref;
        std::vector<int32_t> bias, m0, sh;
        if (!(load(d + "in.bin", in) && load(d + "weights.bin", wg) && load(d + "lut.bin", lut) &&
              load(d + "out_ref.bin", ref) && load(d + "bias.bin", bias) && load(d + "m0.bin", m0) &&
              load(d + "shift.bin", sh))) { printf("%s: missing files\n", name); return 1; }

        std::vector<int8_t> out((size_t)ho * wo * coutp, 0);
        conv_engine(in.data(), wg.data(), bias.data(), m0.data(), sh.data(), lut.data(), out.data(),
                    cinp, coutp, h, w, k, s, pad);

        long bad = 0, first = -1;
        for (size_t i = 0; i < out.size(); i++)
            if (out[i] != ref[i]) { if (first < 0) first = (long)i; bad++; }
        total++;
        printf("%s: k=%d s=%d cin=%d cout=%d in=%dx%d out=%dx%d  %s",
               name, k, s, cinp, coutp, h, w, ho, wo, bad ? "FAIL" : "PASS");
        if (bad) {
            failed++;
            printf("  (%ld of %zu bytes differ, first at %ld: got %d, expected %d)",
                   bad, out.size(), first, out[first], ref[first]);
        }
        printf("\n");
    }
    fclose(lf);
    printf("%d/%d test vectors passed\n", total - failed, total);
    return failed ? 1 : 0;
}
