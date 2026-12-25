// Testbench (v2): runs conv_engine on every test vector exported by quantize.py and checks
// the output byte for byte against the bit-exact Python reference.
// Usage:  tb_conv [path/to/testvectors]     (default: ./testvectors)
#include <cstdio>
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

static std::vector<v16_t> pack(const std::vector<int8_t> &b) {
    std::vector<v16_t> w(b.size() / 16);
    for (size_t j = 0; j < w.size(); j++)
        for (int i = 0; i < 16; i++) w[j].range(8 * i + 7, 8 * i) = (ap_uint<8>)(uint8_t)b[j * 16 + i];
    return w;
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
        std::vector<v16_t> inw = pack(in), wgw = pack(wg), outw((size_t)ho * wo * coutp / 16, 0);
        conv_engine(inw.data(), wgw.data(), bias.data(), m0.data(), sh.data(), lut.data(), outw.data(),
                    cinp, coutp, h, w, k, s, pad);
        long bad = 0, first = -1; int got = 0, exp = 0;
        for (size_t j = 0; j < outw.size(); j++)
            for (int i = 0; i < 16; i++) {
                int8_t g = (int8_t)(ap_int<8>)outw[j].range(8 * i + 7, 8 * i);
                if (g != ref[j * 16 + i]) { if (first < 0) { first = j * 16 + i; got = g; exp = ref[first]; } bad++; }
            }
        total++;
        printf("%s: k=%d s=%d cin=%d cout=%d in=%dx%d out=%dx%d  %s", name, k, s, cinp, coutp, h, w, ho, wo,
               bad ? "FAIL" : "PASS");
        if (bad) { failed++; printf("  (%ld bytes differ, first at %ld: got %d, expected %d)", bad, first, got, exp); }
        printf("\n");
    }
    fclose(lf);
    printf("%d/%d test vectors passed\n", total - failed, total);
    return failed ? 1 : 0;
}
