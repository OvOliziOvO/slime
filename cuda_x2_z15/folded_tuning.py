"""CUDA instruction layouts for full-width SM 8.6 searches."""
import re

def selected_carry(program):
    """Apply the shared low-word carry after choosing the X phase."""
    for col in range(2):
        a = f"add.cc.u32 lo,xlo{col},zlo;\n"
        p = program.index(a)
        q = program.index(f"selp.b32 pa{col+2},",p)
        end = program.index("\n",q)+1
        code = program[p:end]
        for source in (col, col+4, col+2, col+6):
            code = code.replace(f"addc.u32 shifted_x{source},xhi{source},0;\n","")
        code = code.replace(f"add.s32 s,shifted_x{col},z0; add.s32 s,s,w;",
                            f"add.s32 s,xhi{col},z0; addc.u32 s,s,w;")
        for k in (col,col+2):
            code = code.replace(f"selp.b32 pa{k},shifted_x{k},shifted_x{k+4},ev{col};",
                                f"selp.b32 pa{k},xhi{k},xhi{k+4},ev{col}; addc.u32 pa{k},pa{k},0;")
        assert "shifted_x" not in code
        program = program[:p]+code+program[end:]
    return program

def shorter_copy(program):
    """Alternate between the two aligned 256-byte Z buffers."""
    block = program.index("Main:\n")
    row = program.index("{ .reg .b32 row_ptr,row_iter;",block)
    new = """Main:
mov.u32 pipe_read,pipe_base;
xor.b32 pipe_base,pipe_base,256;
xor.b32 pipe_next,pipe_next,256;
add.u64 pipe_source,pipe_source,256;
@pipe_copy cp.async.ca.shared.global [pipe_next],[pipe_source],16; cp.async.commit_group;
"""
    return program[:block]+new+program[row:]

def unroll_draw(program):
    """Draw four rows from fixed offsets in the prefetched block."""
    first = program.index("DrawRow:\n")
    last = program.index("add.u64 za,za,64;", first)
    end = program.index("cp.async.wait_group 0;",last)
    body = program[first + len("DrawRow:\n"):last]
    parts = []
    for row in range(4):
        part = re.sub(r"\[pipe_read\+(\d+)\]",
                      lambda m:f"[pipe_read+{int(m[1])+64*row}]",body)
        part = part.replace("mov.u32 xaddr,row_ptr;",f"add.u32 xaddr,row_ptr,{16*row};")
        assert part.count("ld.shared.v4.u32") == 4
        parts.append(part)
    return program[:first]+"".join(parts)+"add.u64 za,za,256;\n}\n"+program[end:]

def parallel_parity(program):
    """Build both parity masks directly from the same bitmap."""
    pat = re.compile(r"and\.b32 (\w+),(\w+),(parity|par);\s*xor\.b32 (\w+),\2,\1;")
    program,n = pat.subn(lambda m:f"and.b32 {m[1]},{m[2]},{m[3]};\nlop3.b32 {m[4]},{m[2]},{m[3]},0,0x30;",program)
    assert n >=14
    return program

def reuse_clipped_bound(program):
    """Reuse the Tensor corner sum for lanes whose byte totals are exact."""
    declaration = ".reg .pred quad_pass,quad_warp;"
    assert program.count(declaration)==1
    program = program.replace(declaration,
        ".reg .pred quad_pass,quad_warp,quad_heavy; .reg .b32 quad_clipped;")
    corner = (
        "and.b32 k,quad_marks,0x60606060; setp.ne.u32 heavy,k,0;\n"
        "@!heavy sub.u32 cut,quad_upper,remove;\n"
        "@!heavy and.b32 quad_flags,cut,0x80808080;"
    )
    assert program.count(corner)==7
    program = program.replace(corner,
        "and.b32 k,quad_marks,0x60606060; setp.ne.u32 quad_heavy,k,0;\n"
        "@!quad_heavy sub.u32 quad_clipped,quad_upper,remove;\n"
        "@!quad_heavy and.b32 quad_flags,quad_clipped,0x80808080;")
    pattern = re.compile(
        r"(?P<start>and\.b32 flags,quad_flags,\d+; setp.eq.u32 skip,flags,0; @skip bra Skip_(?P<band>\d+);\n)"
        r"(?P<restore>prmt\.b32 lo_bytes,.*?bfe\.u32 slice,quad_fresh,(?P<shift>\d+),8;\n"
        r"dp4a\.u32\.u32 bound,counts,0x01010101,slice;\n)"
        r"(?P<mid>.*?)(?P<clip>add\.s32 slot0,r,.*?)"
        r"(?P<end>\nsetp.lt.s32 skip,bound,minimum;\n@skip bra Skip_(?P=band);\n"
        r"add\.s32 slot0,r,.*?\nsetp.lt.s32 skip,bound,minimum;\n@skip bra Skip_(?P=band);\n)",
        re.S,
    )

    def rewrite(match):
        band, shift = match["band"], match["shift"]
        restore = (f"@!quad_heavy bra ReuseTensor_{band};\n" + match["restore"] +
                   f"bra RestoredBound_{band};\nReuseTensor_{band}:\n"
                   f"bfe.u32 bound,quad_clipped,{shift},8; sub.u32 bound,bound,quad_shift;\n"
                   f"RestoredBound_{band}:\n")
        return (match["start"] + restore + match["mid"] +
                f"@!quad_heavy bra SkipTensorCorners_{band};\n" +
                match["clip"] + match["end"] + f"SkipTensorCorners_{band}:\n")

    program, replaced = pattern.subn(rewrite, program)
    assert replaced == 28,replaced
    return program

def pipeline_pairs(program):
    """Load and align the next pair before counting the current pair."""
    start = program.index("selp.b32 ma,zero,mask,shifted;")
    end = program.index("add.u32 iter,iter,1;",start)
    block = program[start:end]
    starts = list(re.finditer(r"ld\.shared\.v2\.u32 \{fragment,pair_word\},\[pair_hot\+\d+\];",block))
    assert len(starts)==7
    parts = [block[m.start():starts[i+1].start() if i+1<len(starts) else len(block)]
             for i,m in enumerate(starts)]
    counts = []
    for item in parts:
        lines = item.splitlines(keepends=True)
        assert lines[0].startswith("ld.shared.v2") and lines[1].startswith("ld.shared.v2")
        assert lines[2].startswith("@shifted shf") and lines[3].startswith("@shifted shf")
        m = next(i for i, line in enumerate(lines) if line.startswith("mma.sync.aligned.m16n8k256"))
        counts.append(("".join(lines[:2]),"".join(lines[2:4]),"".join(lines[4:m]),
                       lines[m],"".join(lines[m+1:])))
    result = [block[:starts[0].start()]]
    for k,(loads,align,combine,mma,body) in enumerate(counts):
        if k == 0:
            result.extend((loads,align))
        result.append(combine)
        if k + 1 < len(counts):
            result.extend(counts[k+1][:2])
        result.extend((mma,body))
    return program[:start]+"".join(result)+program[end:]

def full_width_draw(program, bands):
    program = unroll_draw(shorter_copy(selected_carry(program)))
    if bands == 14:
        program = parallel_parity(program)
    elif bands == 15:
        program = reuse_clipped_bound(program)
    return pipeline_pairs(program)
