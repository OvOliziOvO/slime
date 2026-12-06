"""Reuse Java's low 18 bits at X and Z offsets of two phase periods."""
import re

import numpy as np

from .x_phase import PERIOD


FOLDED_THREADS = 256
FOLDED_OUTPUT = 2 * FOLDED_THREADS - 16
FOUR_PHASE_WIDTH = 4 * PERIOD


def folded_columns(width):
    return width // FOUR_PHASE_WIDTH * FOUR_PHASE_WIDTH


def folded_x_tiles(width):
    """Each tile covers the same interval in four complete X periods."""
    return np.array([
        (base + start, min(FOLDED_OUTPUT, PERIOD - start))
        for base in range(0, width, FOUR_PHASE_WIDTH)
        for start in range(0, PERIOD, FOLDED_OUTPUT)
    ], dtype=np.uint32)


def folded_z_ranges(width):
    """Return each parity class as (origin, logical rows, physical span)."""
    full, remainder = divmod(width, PERIOD)
    for parity in range(2):
        origin = parity * PERIOD
        if origin < width:
            rows = (full + 1 - parity) // 2 * PERIOD
            yield origin, rows + (remainder if full % 2 == parity else 0), width - origin


def same_z_phase(program, bands):
    """All Z bands use the same selected X phase when Z advances by 2*PERIOD."""
    program, count = re.subn(r"add\.s32 za_sel,pb([0-3]),z(\d+);",
                             r"add.s32 za_sel,pa\1,z\2;", program)
    assert count == 4 * (bands // 2)
    program = re.sub(r"^selp\.b32 pb[0-3],.*;\n", "", program, flags=re.M)
    for complement, selected, source, parity in (
        ("fb", "b", "pair_word", "parity"),
        ("c3", "c1", "pair_raw", "par"),
    ):
        old = f"and.b32 {complement},{source},{parity}; xor.b32 {selected},{source},{complement};"
        new = f"and.b32 {selected},{source},{parity}; xor.b32 {complement},{source},{selected};"
        assert program.count(old) == bands // 2
        program = program.replace(old, new)
    return program


def fold_x_words(program, bands, rows):
    """Paint two X slices while sharing their carry, parity and mod-5 bias.

    The producer warp calculates 64 X positions per slice. Each slice has
    512 columns in shared memory, including 16 columns of halo. The consumers
    retain the existing Tensor fragments and use the true X for each slice.
    """
    slice_columns = 2 * FOLDED_THREADS
    slice_pitch = slice_columns // 2
    plane_pitch = rows * FOLDED_THREADS // 2

    def replace(old, new):
        nonlocal program
        assert program.count(old) == 1, old
        program = program.replace(old, new)

    replace(".reg .b32 xlo<4>, xhi<8>;",
            ".reg .b32 xlo<2>, xhi<8>, paint, paint_word, strip, local_x;")
    replace("shl.b32 lx,warp,7;", "mul.lo.u32 lx,warp,64;")
    replace(
        "shl.b32 hop,tid,2; add.s32 gx_tile,x_start,x_origin; add.s32 gx_tile,gx_tile,hop;\n"
        "sub.s32 vx_tile,x_width,hop; min.s32 vx_tile,vx_tile,4;",
        f"shl.b32 hop,tid,2; div.u32 strip,hop,{slice_columns}; rem.u32 local_x,hop,{slice_columns};\n"
        f"mad.lo.u32 gx_tile,strip,{2*PERIOD},x_start; add.s32 gx_tile,gx_tile,x_origin; add.s32 gx_tile,gx_tile,local_x;\n"
        "sub.s32 vx_tile,x_width,local_x; min.s32 vx_tile,vx_tile,4;\n"
        "div.u32 paint,warp,2; rem.u32 paint_word,warp,2;\n"
        "mul.lo.u32 paint_word,paint_word,8; mad.lo.u32 paint,paint,64,paint_word;",
    )

    begin = program.index("ld.global.u64 value64, [xa+0];")
    end = program.index("mov.b32 histlo0,", begin)
    loads = []
    for col in range(4):
        base, strip = col % 2, col // 2
        for phase in range(2):
            offset = 8 * (32 * base + (2 * strip + phase) * PERIOD)
            loads.append(f"ld.global.u64 value64,[xa+{offset}];")
            if not strip and not phase:
                loads.append(f"cvt.u32.u64 xlo{base},value64; shl.b32 xlo{base},xlo{base},16;")
            loads.append(f"shr.u64 ptr64,value64,16; cvt.u32.u64 xhi{col+4*phase},ptr64;")
    program = program[:begin] + "\n".join(loads) + "\n" + program[end:]
    replace("mad.lo.u32 row_ptr,warp,64,row_ptr;", "add.u32 row_ptr,row_ptr,paint;")

    begin = program.index("add.cc.u32 lo, xlo0, zlo;")
    end = program.index("sub.u32 pair_draw,xaddr,mem;", begin)
    lower = ["{", ".reg .u32 shifted_x<8>;"]
    for col in range(2):
        lower.append(f"add.cc.u32 lo,xlo{col},zlo;")
        for reg in (col, col+4, col+2, col+6):
            lower.append(f"addc.u32 shifted_x{reg},xhi{reg},0;")
        lower.extend([
            "xor.b32 u,lo,0xe4320000;",
            "mul.wide.u32 product,u,0xdeece66d; add.u64 product,product,720896;",
            "shr.u64 product,product,32; cvt.u32.u64 w,product;",
            f"add.s32 s,shifted_x{col},z0; add.s32 s,s,w;",
            f"and.b32 k,s,2; setp.eq.u32 ev{col},k,0;",
            f"vote.sync.ballot.b32 b{col},ev{col},0xffffffff;",
            f"and.b32 k,s,1; sub.s32 bias{col},w,k; mad.lo.s32 bias{col},bias{col},0xcccccccd,u;",
        ])
        for reg in (col, col+2):
            lower.extend([
                f"selp.b32 pa{reg},shifted_x{reg},shifted_x{reg+4},ev{col};",
                f"selp.b32 pb{reg},shifted_x{reg+4},shifted_x{reg},ev{col};",
            ])
    lower.extend([
        "@leader st.shared.v2.u32 [xaddr+0],{b0,b1};",
        f"@leader st.shared.v2.u32 [xaddr+{slice_pitch}],{{b0,b1}};",
        "}",
    ])
    program = program[:begin] + "\n".join(lower) + "\n" + program[end:]
    program = re.sub(r",bias([0-3]); setp.le.u32 hit,res,858993456;",
                     lambda m: f",bias{int(m[1])%2}; setp.le.u32 hit,res,858993456;", program)
    for band_pair in range(bands // 2):
        plane = (1 + 2 * band_pair) * plane_pitch
        replace(f"@leader st.shared.v4.u32 [pair_draw+{plane+16}],{{b2,c2,b3,c3}};",
                f"@leader st.shared.v4.u32 [pair_draw+{plane+2*slice_pitch}],{{b2,c2,b3,c3}};")
    if bands % 2:
        plane = bands * plane_pitch
        replace(f"@leader st.shared.v4.u32 [xaddr+{plane}],{{b0,b1,b2,b3}};",
                f"@leader st.shared.v2.u32 [xaddr+{plane}],{{b0,b1}};\n"
                f"@leader st.shared.v2.u32 [xaddr+{plane+slice_pitch}],{{b2,b3}};")
    return program



Z_COPY_BYTES = 512
Z_PACKED_HALO = 24


def prefetch_z_rows(program, bands):
    """Copy four 64-byte rows while the current four rows are being drawn."""
    if bands == 15:
        # With fifteen bands the static bitmap ring already uses 48 KiB.
        program = program.replace(
            ".visible .entry search_phase",
            ".extern .shared .align 512 .b8 z_pipe[];\n.visible .entry search_phase", 1,
        )
        shared = ""
    else:
        shared = f".shared .align 512 .b8 z_pipe[{Z_COPY_BYTES}];\n"
    declarations = (
        ".reg .u64 pipe_source; .reg .u32 pipe_base,pipe_side,pipe_lane,pipe_next,pipe_read;\n"
        ".reg .pred pipe_copy;\n"
    )
    reg = ".reg .b64 X, Z, scores, sample, xa, za, ptr64, value64;"
    assert program.count(reg) == 1
    program = program.replace(reg, shared + reg + "\n" + declarations, 1)
    initial = """mov.u32 pipe_base,z_pipe; mov.u32 pipe_side,0; setp.lt.u32 pipe_copy,tid,16;
shl.b32 pipe_lane,tid,4; add.u32 pipe_next,pipe_base,pipe_lane;
cvt.u64.u32 pipe_source,pipe_lane; add.u64 pipe_source,za,pipe_source;
@pipe_copy cp.async.ca.shared.global [pipe_next],[pipe_source],16;
cp.async.commit_group; cp.async.wait_group 0;
"""
    marker = "mov.u32 r, 3; mov.u32 iter, 0; bar.sync 0;"
    assert program.count(marker) == 1
    program = program.replace(marker, initial + marker, 1)

    tick = """
add.u32 pipe_read,pipe_base,pipe_side; xor.b32 pipe_side,pipe_side,256;
add.u32 pipe_next,pipe_lane,pipe_side; add.u32 pipe_next,pipe_next,pipe_base;
cvt.u64.u32 pipe_source,pipe_lane; add.u64 pipe_source,za,pipe_source; add.u64 pipe_source,pipe_source,256;
@pipe_copy cp.async.ca.shared.global [pipe_next],[pipe_source],16; cp.async.commit_group;
"""
    program = program.replace("Main:\n", "Main:\n" + tick, 1)
    first = program.index("DrawRow:")
    barrier = program.index("bar.sync 0;", first)
    draw, n = re.subn(
        r"ld\.global\.nc\.v4\.u32 (\{[^}]+\}),\[za\+(\d+)\];",
        r"ld.shared.v4.u32 \1,[pipe_read+\2];",
        program[first:barrier],
    )
    assert n == 4
    draw = draw.replace("add.u64 za,za,64;", "add.u64 za,za,64; add.u32 pipe_read,pipe_read,64;")
    # Wait before the existing barrier. The next iteration reads this buffer;
    # the other buffer stays valid until both the readers and the copy finish.
    return program[:first] + draw + "cp.async.wait_group 0;\n" + program[barrier:]
