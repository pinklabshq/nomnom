#!/usr/bin/env python3
"""Regenerate build/gen/kernels_src.c: MSL sources as a C string."""
import glob, os
os.makedirs("build/gen", exist_ok=True)
srcs = []
for p in sorted(glob.glob("src/gpu/kernels/*.metal")):
    srcs.append(open(p).read())
blob = chr(10).join(srcs)
out = ["/* generated MSL source - see tools/gen_kernels_src.py */", "#include <stddef.h>", "const char nn_kernels_msl[] = {"]
for i in range(0, len(blob), 32):
    out.append("  " + ",".join(str(b) for b in blob[i:i+32].encode()) + ",")
out.append("  0,")
out.append("};")
out.append("const size_t nn_kernels_msl_len = %d;" % len(blob))
open("build/gen/kernels_src.c", "w").write(chr(10).join(out))
print("kernels_src.c: %d bytes of MSL" % len(blob))
