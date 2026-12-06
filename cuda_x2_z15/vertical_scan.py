"""Vertical 4Z x 2X byte-packed bitmap and producer/consumer interleaved PTX kernels for SM 80+."""
import re

from .xp_support import HEADER, make_pack

PERIOD = 131072
MMA = "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc"
MAIN_BASE_MODE = "sums_im6_g4_st_carry_bias_skip_j13"
TAIL_MODE = "sums_im8_g2_bias_skip"


def _vertical_program(template, bands, tag="v2", threads=256, resident=2):
    mode = tag.split("_")
    roll = "roll" in mode
    cut = "cut" in mode
    ring_slots = 2 if roll else (5 if "s5" in mode else 6)
    ringbytes = (1 + bands) * 2 * threads * ring_slots
    stride = (1 + bands) * 2 * threads
    prefix = template[:template.index("mul.lo.u32 lx,warp,64;")]
    prefix = (
        re.sub(r"ring\[\d+\]", f"ring[{ringbytes}]", prefix)
        .replace(".minnctapersm 2", f".minnctapersm {resident}")
        .replace(".maxntid 256", f".maxntid {threads}")
    )
    out = [prefix]
    emit = out.append
    emit(f"""
.reg .u32 pos,pp,bandptr,xx0,xx1,xx2,xx3,xp0,xp1,tile,loop,flag;
.reg .u32 hotA,hotB,headA,headB,tailA,tailB,aa,ab,ba,bb,par0,par1;
.reg .pred pass,wp,do_feed;
.reg .u32 localcol,pre_addr,post_addr,read_addr,ppair;
mad.lo.u32 lx,tid,2,x_start;
mul.wide.u32 xa,lx,8; add.u64 xa,X,xa;
mul.wide.u32 za,z_local,64; add.u64 za,Z,za;
mov.u32 mem,ring; mov.u32 zero,0;
shr.u32 strip,tid,{(threads // 2).bit_length() - 1}; and.b32 local_x,tid,{threads // 2 - 1}; shl.b32 local_x,local_x,2;
mad.lo.u32 gx_tile,strip,{2 * PERIOD},x_start; add.s32 gx_tile,gx_tile,x_origin; add.s32 gx_tile,gx_tile,local_x;
sub.s32 vx_tile,x_width,local_x; min.s32 vx_tile,vx_tile,4;
and.b32 rowfrag,lane,3;
shr.u32 localcol,lane,2; mad.lo.u32 pos,warp,64,0;
mad.lo.u32 pos,localcol,8,pos; mad.lo.u32 pos,rowfrag,4,pos;
and.b32 pos,pos,{2 * threads - 1};
and.b32 bit,lane,4; setp.ne.u32 shifted,bit,0;
""")
    for name in ("hot", "head", "tail"):
        ds = [0, 0, 0, 0] if name == "hot" else ([6, 4, 3, 2] if name == "head" else [2, 3, 4, 6])

        def mask_for(lane_id):
            start = lane_id // 8 * 4
            return sum(
                1 << (4 * c + h)
                for c in range(8)
                for h, d in enumerate(ds)
                if 0 <= (x := lane_id % 4 * 8 + c - start) < 20
                and (name == "hot" or x < d or x >= 20 - d)
            )

        grouping = {}
        for lane_id in range(32):
            grouping.setdefault(mask_for(lane_id), []).append(lane_id)
        emit("mov.u32 mask,0;")
        for val, lanes in grouping.items():
            if val:
                bitmask = sum(1 << lane_id for lane_id in lanes)
                emit(
                    f"shr.u32 bit,{bitmask},lane; and.b32 bit,bit,1; "
                    f"setp.ne.u32 pass,bit,0; @pass mov.u32 mask,{val};"
                )
        emit(f"selp.u32 {name}A,0,mask,shifted; selp.u32 {name}B,mask,0,shifted;")

    for col in range(2):
        for j in range(4):
            emit(f"ld.global.u64 value64,[xa+{8 * (col + j * PERIOD)}];")
            if j == 0:
                emit(f"cvt.u32.u64 xlo{col},value64; shl.b32 xlo{col},xlo{col},16;")
            emit(f"shr.u64 ptr64,value64,16; cvt.u32.u64 xhi{col + j * 2},ptr64;")

    pairs = (bands + 1) // 2
    for i in range(pairs):
        for j in range(5):
            emit(f'.reg .b32 h{i}_{j}; mov.b32 h{i}_{j},{"quad_bias" if j == 4 else "0"};')

    emit(f"""
mov.u32 quad_marks,0;
mov.u32 tile,0;
mov.u32 pipe_base,z_pipe; setp.lt.u32 pipe_copy,tid,16;
shl.b32 pipe_lane,tid,4; add.u32 pipe_next,pipe_base,pipe_lane;
cvt.u64.u32 pipe_source,pipe_lane; add.u64 pipe_source,za,pipe_source;
@pipe_copy cp.async.ca.shared.global [pipe_next],[pipe_source],16;
cp.async.commit_group; cp.async.wait_group 0;
mov.u32 iter,0; bar.sync 0;
Main:
mov.u32 pipe_read,pipe_base; xor.b32 pipe_base,pipe_base,256;
xor.b32 pipe_next,pipe_next,256; add.u64 pipe_source,pipe_source,256;
@pipe_copy cp.async.ca.shared.global [pipe_next],[pipe_source],16;
cp.async.commit_group;
mad.lo.u32 post_addr,tile,{stride},mem;
{{
.reg .b32 zz<16>,u,s,k,w,lo,pa,pb,bias,par,word<8>,addr,ptr,sa,sb,frac,c,xx;
.reg .pred ev;
.reg .b64 product;
mov.u32 par,0;""")
    for j in range(pairs):
        emit(f"mov.u32 word{j},0;")
    for row in range(4):
        for j in range(0, 16, 4):
            emit(f"ld.shared.v4.u32 {{zz{j},zz{j+1},zz{j+2},zz{j+3}}},[pipe_read+{64*row+4*j}];")
        for col in range(2):
            idx = 4 * col + row
            emit(f"""add.cc.u32 lo,xlo{col},zz15;
xor.b32 u,lo,0xe4320000;
mul.wide.u32 product,u,0xdeece66d; add.u64 product,product,720896;
shr.u64 product,product,32; cvt.u32.u64 w,product;
add.s32 s,xhi{col},zz0; addc.u32 s,s,w;
and.b32 k,s,2; setp.eq.u32 ev,k,0;
@ev or.b32 par,par,{1 << idx};
and.b32 k,s,1; sub.s32 bias,w,k; mad.lo.s32 bias,bias,0xcccccccd,u;
selp.b32 pa,xhi{col},xhi{col + 2},ev; addc.u32 pa,pa,0;
selp.b32 pb,xhi{col + 4},xhi{col + 6},ev; addc.u32 pb,pb,0;
add.u32 bias,bias,0x48cd0000;""")
            for j in range(bands):
                emit(f"""add.u32 sa,pa,zz{j}; xor.b32 sa,sa,0x5e434; mad.lo.s32 sa,sa,-969973431,bias;
add.u32 sb,pb,zz{j}; xor.b32 sb,sb,0x5e434; mad.lo.s32 sb,sb,-969973431,bias;
prmt.b32 frac,sa,sb,0x7632;
mov.b32 xx,0x48cd48cd; set.ge.u32.f16x2 c,frac,xx;
lop3.b32 word{j // 2},c,{0x10001 << (8 * (j % 2) + idx)},word{j // 2},0xea;""")
    emit(f"add.u32 addr,post_addr,tid; st.shared.u8 [addr],par; st.shared.u8 [addr+{threads}],par;")
    emit("and.b32 xx,tid,0xfffffffc; add.u32 bandptr,addr,xx;")
    for j in range(bands):
        for t in range(2):
            addr = (
                f"bandptr+{(1 + (j & ~1)) * 2 * threads + 4 * (j % 2) + 2 * threads * t}"
                if j != 14
                else f"addr+{15 * 2 * threads + threads * t}"
            )
            emit(f"shr.u32 xx,word{j // 2},{8 * (j % 2 + 2 * t)}; st.shared.u8 [{addr}],xx;")
    emit("""}
cp.async.wait_group 0;
bar.sync 0;
shl.b32 z_group,iter,2; add.s32 z_group,z_group,-16;
sub.s32 vz_tile,z_height,z_group; min.s32 vz_tile,vz_tile,4;
setp.le.s32 invalid,vx_tile,0;
setp.lt.or.s32 invalid,z_group,0,invalid;
add.u32 read_addr,post_addr,pos;
mad.lo.u32 ppair,pos,2,post_addr;
ld.shared.u32 par0,[read_addr];
.reg .u32 fresh,upper,top,bot,old,marks,card,delta,a0,a1;
""")

    def load_pair(pair_idx, word, ptr, par):
        off = (1 + 2 * pair_idx) * 2 * threads
        if pair_idx == 7:
            emit(f"ld.shared.u32 a0,[{word}+{off}]; mov.b32 a1,0;")
        else:
            emit(f"ld.shared.v2.u32 {{a0,a1}},[{ptr}+{off}];")
        emit(
            f"and.b32 aa,a0,{par}; and.b32 ab,a1,{par};\n"
            f"lop3.b32 ba,a0,{par},0,0x30; lop3.b32 bb,a1,{par},0,0x30;"
        )

    def emit_mma(name, reg, acc=False):
        accum = "xx0,xx2,xx1,xx3" if acc else "zero,zero,zero,zero"
        emit(f"{MMA} {{xx0,xx2,xx1,xx3}},{{aa,ab,ba,bb}},{{{name}A,{name}B}},{{{accum}}};")
        if reg:
            emit(
                f"mad.lo.u32 xp0,xx1,256,xx0; mad.lo.u32 xp1,xx3,256,xx2; "
                f"mad.lo.u32 {reg},xp1,65536,xp0;"
            )

    cold = []
    for i in range(pairs):
        h = lambda j: f"h{i}_{j}"
        load_pair(i, "read_addr", "ppair", "par0")
        emit_mma("hot", "fresh")
        if roll:
            emit_mma("head", "top")
        emit(f"add.u32 upper,{h(4)},fresh;")
        if roll:
            emit(f"sub.u32 {h(4)},upper,{h(3)};")
            emit(
                f"mov.u32 {h(3)},{h(2)}; mov.u32 {h(2)},{h(1)}; "
                f"add.u32 {h(1)},{h(0)},top; sub.u32 {h(0)},fresh,top;"
            )
        else:
            emit(f"sub.u32 {h(4)},upper,{h(3)};")
            for j in (3, 2, 1):
                emit(f"mov.b32 {h(j)},{h(j - 1)};")
            emit(f"mov.u32 {h(0)},fresh;")
        emit("lop3.b32 quad_marks,fresh,0x60606060,quad_marks,0xea;")
        if roll and cut:
            emit_mma("tail", "bot")
            emit("sub.u32 upper,upper,bot;")
        emit(f"""lop3.b32 flag,upper,0x80808080,quad_marks,0xea;
setp.ne.and.u32 pass,flag,0,!invalid;
vote.sync.any.pred wp,pass,0xffffffff;
@wp bra.uni Cold{i};
Go{i}:""")
        cold_start = len(out)
        emit(f"Cold{i}:")
        if not roll:
            emit_mma("tail", None)
            emit(f"""add.s32 pre_addr,tile,-4; setp.lt.s32 wp,pre_addr,0;
@wp add.u32 pre_addr,pre_addr,{ring_slots};
mad.lo.u32 pre_addr,pre_addr,{stride},mem;
add.u32 pp,pos,pre_addr; mad.lo.u32 bandptr,pos,2,pre_addr;
ld.shared.u32 par1,[pp];""")
            load_pair(i, "pp", "bandptr", "par1")
            emit_mma("head", "bot", True)
        elif not cut:
            emit_mma("tail", "bot")
        if not (roll and cut):
            emit("sub.u32 upper,upper,bot; lop3.b32 flag,upper,0x80808080,quad_marks,0xea;")
        emit(f"setp.eq.or.u32 pass,flag,0,invalid; @pass bra Go{i};")
        for field in range(4):
            j = 2 * i + (field % 2)
            if j >= bands:
                continue
            emit(f"""{{
.reg .u32 zz,vz,gz,gx;
.reg .u64 ticket,dest;
and.b32 card,flag,{255 << (8 * field)};
setp.eq.u32 pass,card,0; @pass bra Skip{i}_{field};
add.u32 zz,z_local,{2 * PERIOD * j}; add.u32 zz,zz,z_group;
sub.s32 vz,slab,zz; min.s32 vz,vz,vz_tile;
setp.le.s32 pass,vz,0; @pass bra Skip{i}_{field};
atom.global.add.u64 ticket,[written],1;
setp.ge.u64 pass,ticket,max_queue; @pass bra Skip{i}_{field};
shl.b64 dest,ticket,4; add.u64 dest,queue,dest;
add.s32 gx,gx_tile,{(field // 2) * PERIOD};
add.s32 gz,z_origin,zz;
st.global.v4.u32 [dest],{{gx,gz,vx_tile,vz}};
Skip{i}_{field}:
}}""")
        emit(f"bra Go{i};")
        cold.extend(out[cold_start:])
        del out[cold_start:]
    if ring_slots == 5:
        emit("bar.sync 0;")
    emit(f"""add.u32 tile,tile,1; setp.eq.u32 wp,tile,{ring_slots}; @wp mov.u32 tile,0;
add.u32 iter,iter,1;
setp.lt.u32 continuation,iter,groups; @continuation bra.uni Main;
ret;""")
    out.extend(cold)
    return "\n".join(out) + "\n}\n"


def _apply_sums(p, bands):
    for i in range((bands + 1) // 2):
        a = p.index(f"add.u32 upper,h{i}_4,fresh;")
        q = p.index("lop3.b32 quad_marks", a)
        replacement = f"add.u32 upper,h{i}_3,quad_bias; add.u32 upper,upper,fresh;\n"
        for j in (3, 2, 1):
            replacement += f"add.u32 h{i}_{j},fresh,h{i}_{j - 1};\n"
        replacement += f"mov.u32 h{i}_0,fresh;\n"
        p = p[:a] + replacement + p[q:]
    return p


def _apply_storepack(p, bands):
    threads = int(re.search(r"\.maxntid (\d+)", p)[1])
    a = p.index("and.b32 xx,tid,0xfffffffc; add.u32 bandptr,addr,xx;")
    q = p.index("shr.u32 xx,word7,0;", a) if bands == 15 else p.index("}\ncp.async.wait_group 0;", a)
    buf = ["add.u32 bandptr,addr,tid;\n"]
    for i in range(7):
        off = (1 + 2 * i) * 2 * threads
        buf.append(
            f"st.shared.u16 [bandptr+{off}],word{i}; shr.u32 xx,word{i},16; "
            f"st.shared.u16 [bandptr+{off + 2 * threads}],xx;\n"
        )
    p = p[:a] + "".join(buf) + p[q:]
    p = p.replace(".reg .u32 fresh,", ".reg .u32 zzz0,zzz1,fresh,")
    return re.sub(
        r"ld\.shared\.v2\.u32 \{a0,a1\},(\[[^\]]+\]);",
        r"ld.shared.v2.u32 {zzz0,zzz1},\1; prmt.b32 a0,zzz0,zzz1,0x6420; prmt.b32 a1,zzz0,zzz1,0x7531;",
        p,
    )


def _apply_group(p, bands, batch):
    n = (bands + 1) // 2
    a = p.index("ld.shared.v2.u32 {a0,a1},[ppair+")
    q = p.index("\n", p.index(f"Go{n - 1}:")) + 1
    head = p[:a] + f".reg .u32 us<{n}>,any_flag,yfresh<{n}>;\n"
    common = p[q:p.index("Cold0:")]
    cold = p[p.index("Cold0:"):]
    fast = p[a:q]
    hot_blocks, cold_fetches = [], []
    for i in range(n):
        whole, fast = fast.split(f"Go{i}:\n", 1)
        upper = whole[:whole.index("lop3.b32 flag,upper")]
        fetch = upper[:upper.index("mma.sync")]
        hot_blocks.append(upper.replace("upper", f"us{i}").replace("fresh", f"yfresh{i}"))
        cold_fetches.append(fetch)
    branch = []
    for i in range(0, n, batch):
        rg = range(i, min(n, i + batch))
        head += "".join(hot_blocks[j] for j in rg)
        head += f"mov.u32 any_flag,us{i};\n"
        for j in rg[1:]:
            head += f"or.b32 any_flag,any_flag,us{j};\n"
        head += (
            "lop3.b32 flag,any_flag,0x80808080,quad_marks,0xea;\n"
            "setp.ne.and.u32 pass,flag,0,!invalid;\n"
            "vote.sync.any.pred wp,pass,0xffffffff;\n"
            f"@wp bra.uni Check{i};\n"
            f"Continue{i}:\n"
        )
        branch.append(f"Check{i}:\n")
        for j in rg:
            branch.append(
                f"mov.b32 upper,us{j};\n"
                "lop3.b32 flag,upper,0x80808080,quad_marks,0xea;\n"
                "setp.ne.and.u32 pass,flag,0,!invalid;\n"
                "vote.sync.any.pred wp,pass,0xffffffff;\n"
                f"@!wp bra.uni Go{j};\n"
                f"{cold_fetches[j]}\n"
                f"bra.uni Cold{j};\n"
                f"Go{j}:\n"
            )
        branch.append(f"bra.uni Continue{i};\n")
    return head + common + "".join(branch) + cold


def _apply_interleave(p, bands, spots):
    a = p.index("Main:")
    head, body = p[:a], p[a:]
    nt = int(re.search(r"\.maxntid (\d+)", p)[1])
    stride = (1 + bands) * 2 * nt
    init = [".reg .u32 prev, hotptr; .reg .pred more;\nmov.u32 tile,1; mov.u32 prev,0; mad.lo.u32 pp,tid,4,mem;"]
    for i in range(0, stride, 4 * nt):
        init.append(f"st.shared.b32 [pp+{i}],zero;")
    head = head.replace("mov.u32 iter,0; bar.sync 0;", "\n".join(init) + "\nmov.u32 iter,0; bar.sync 0;")
    a = body.index("mov.u32 par,0;")
    z = body.index("}\ncp.async.wait_group 0;", a)
    q = body.index("shl.b32 z_group,", z)
    stop = body.index("add.u32 tile,tile,1;", q)
    pre = (
        body[:a]
        .replace("@pipe_copy cp.async", "setp.lt.and.u32 more,iter,groups,pipe_copy; @more cp.async")
        .replace("{\n.reg .b32 zz", "\n.reg .b32 zz")
    )
    draw = body[a:z]
    cons = (
        f"mad.lo.u32 hotptr,prev,{stride},mem;\n"
        + body[q:stop].replace("z_group,z_group,-16", "z_group,z_group,-20").replace("post_addr", "hotptr")
    )
    rest = (
        body[stop:]
        .replace("pre_addr,tile,-4", "pre_addr,prev,-4")
        .replace("setp.lt.u32 continuation,iter,groups", "setp.le.u32 continuation,iter,groups")
    )
    at = [0] + [draw.index(f"ld.shared.v4.u32 {{zz0,zz1,zz2,zz3}},[pipe_read+{i * 64}];") for i in range(1, 4)] + [len(draw)]
    cur = 0
    for idx, spot in enumerate(spots):
        if idx == len(spots) - 1:
            section = cons
        else:
            mark = re.search(r"Continue\d+:\n", cons)
            section, cons = cons[:mark.end()], cons[mark.end():]
        pre += draw[at[cur]:at[spot]] + section
        cur = spot
    return head + pre + draw[at[cur]:] + body[z + 1:q] + "mov.u32 prev,tile;\n" + rest


def _apply_transforms(p, bands, modes):
    for m in modes:
        if m == "carry":
            p = p.replace("addc.u32 pa,pa,0;", "").replace("addc.u32 pb,pb,0;", "")
            p = p.replace("add.u32 sa,pa,zz", "addc.u32 sa,pa,zz").replace("add.u32 sb,pb,zz", "addc.u32 sb,pb,zz")
        elif m.startswith("j"):
            p = _apply_interleave(p, bands, [int(ch) for ch in m[1:]])
        elif m == "sums":
            p = _apply_sums(p, bands)
        elif m == "bias":
            p = p.replace(
                "sub.s32 bias,w,k;",
                f"sub.s32 bias,w,k; add.s32 bias,bias,{(0x48cd0000 * 5) % (1 << 32)};",
            ).replace("add.u32 bias,bias,0x48cd0000;", "")
        elif m == "skip":
            p = p.replace("setp.ne.and.u32 pass,flag,0,!invalid;", "setp.ne.u32 pass,flag,0;")
        elif m == "st":
            p = _apply_storepack(p, bands)
        elif m.startswith("g"):
            p = _apply_group(p, bands, int(m[1:]))
        elif m.startswith("im"):
            limit = int(m[2:])
            idx = -1

            def _sub(match):
                nonlocal idx
                idx += 1
                if idx % 8 >= limit:
                    return match[0]
                return f"mad.lo.u32 {match[1]},c,{-int(match[2]) & 0xffffffff},{match[1]};"

            p = re.sub(r"lop3\.b32 (word\d),c,(\d+),word\d,0xea;", _sub, p)
    return p


def _apply_sched(p, bands, n):
    pat = (
        r"(?:addc\.u32 sa,pa,zz\d+;[^\n]+\naddc\.u32 sb,pb,zz\d+;[^\n]+\n"
        r"prmt\.b32 frac,[^\n]+\nmov\.b32 xx,0x48cd48cd;[^\n]+\n[^\n]+\n){"
        + str(bands)
        + "}"
    )

    def _sub(match):
        vals = match[0].splitlines(True)
        chunks = []
        for j in range(bands):
            ops = "".join(vals[j * 5:j * 5 + 5])
            for old in ("sa", "sb", "frac", "c"):
                ops = re.sub(r"\b" + old + r"\b", f"sched{old}_{j}", ops)
            chunks.append(ops.splitlines(True))
        groups = [list(range(i, min(i + n, bands))) for i in range(0, bands, n)]
        return "".join(chunks[j][k] for grp in groups for k in range(5) for j in grp)

    p, count = re.subn(pat, _sub, p)
    assert count == 8, count
    return p.replace("Main:", ".reg .b32 schedsa_<16>,schedsb_<16>,schedfrac_<16>,schedc_<16>;\nMain:")


def _apply_marks(p, mode_str):
    if "marks" in mode_str:
        p = re.sub(r"lop3\.b32 quad_marks,yfresh\d+,0x60606060,quad_marks,0xea;", "", p)
        p = re.sub(
            r"(Cold\d+:\n)",
            r"\1shr.u32 marks,upper,1; or.b32 marks,marks,upper;\n"
            r"and.b32 marks,marks,0x20202020;\n"
            r"shl.b32 marks,marks,2;\n"
            r"lop3.b32 quad_marks,upper,marks,quad_marks,0xea;\n",
            p,
        )
    if "marks2" in mode_str:
        p = re.sub(
            r"shr\.u32 marks,upper,1; or\.b32 marks,marks,upper;\n"
            r"and\.b32 marks,marks,0x20202020;\n"
            r"shl\.b32 marks,marks,2;\n"
            r"lop3\.b32 quad_marks,upper,marks,quad_marks,0xea;",
            "add.u32 marks,upper,0x60606060; lop3.b32 marks,upper,marks,0x80808080,0x20; or.b32 quad_marks,marks,quad_marks;",
            p,
        )
    return p


def vertical_pack_program():
    """Pack Z terms with even and odd bands grouped contiguously for the tail kernel."""
    program = make_pack(15)
    old = [
        f"st.global.v4.u32 [out{f'+{n * 16}' if n else ''}],"
        + "{"
        + ",".join(f"h{i}" if i < 15 else "lo" for i in range(n * 4, n * 4 + 4))
        + "};"
        for n in range(4)
    ]
    new = [
        "st.global.v4.u32 [out],{h0,h2,h4,h6};",
        "st.global.v4.u32 [out+16],{h8,h10,h12,h14};",
        "st.global.v4.u32 [out+32],{h1,h3,h5,h7};",
        "st.global.v4.u32 [out+48],{h9,h11,h13,lo};",
    ]
    for src, dst in zip(old, new):
        assert program.count(src) == 1
        program = program.replace(src, dst)
    return HEADER + program


def vertical_main_program(folded_template, bands):
    """Build the 4-phase folded vertical interleaved search kernel (14 or 15 Z bands)."""
    assert bands in (14, 15)
    mode = MAIN_BASE_MODE + ("_marks_sched2" if bands == 14 else "_marks2")
    p = _vertical_program(folded_template, bands, mode)
    p = _apply_transforms(p, bands, mode.split("_"))
    if "_sched" in mode:
        p = _apply_sched(p, bands, 2)
    p = _apply_marks(p, mode)
    return p


def vertical_tail_program(folded_template_14, bands):
    """Build the 1-phase X-remainder vertical search kernel (14 or 15 Z bands)."""
    assert bands in (14, 15)
    t = _vertical_program(folded_template_14, 8, "tail", 128, 4)
    a = t.index("mad.lo.u32 lx,tid,2,x_start;")
    q = t.index("sub.s32 vx_tile,", a)
    t = (
        t[:a]
        + "mad.lo.u32 lx,tid,4,x_start;\n"
        + "mul.wide.u32 xa,lx,8; add.u64 xa,X,xa;\n"
        + "mul.wide.u32 za,z_local,64; add.u64 za,Z,za;\n"
        + "mov.u32 mem,ring; mov.u32 zero,0;\n"
        + "shl.b32 local_x,tid,2;\n"
        + "add.u32 gx_tile,x_start,x_origin; add.s32 gx_tile,gx_tile,local_x;\n"
        + t[q:]
    )
    a = t.index("ld.global.u64 value64,")
    q = t.index(".reg .b32 h0_0;", a)
    t = (
        t[:a]
        + "".join(
            f"ld.global.u64 value64,[xa+{8 * j}];\n"
            f"cvt.u32.u64 xlo{j},value64; shl.b32 xlo{j},xlo{j},16;\n"
            f"shr.u64 ptr64,value64,16; cvt.u32.u64 xhi{j},ptr64;\n"
            for j in range(4)
        )
        + t[q:]
    )
    t = t.replace("xlo<2>", "xlo<4>")
    a = t.index("ld.shared.v4.u32 {zz0")
    q = t.index("}\ncp.async.wait_group 0;", a)
    s = []
    emit = s.append
    for row in range(4):
        for j in range(0, 16, 4):
            emit(f"ld.shared.v4.u32 {{zz{j},zz{j+1},zz{j+2},zz{j+3}}},[pipe_read+{64*row+4*j}];")
        for col in range(4):
            idx = 4 * col + row
            emit(f"""add.cc.u32 lo,xlo{col},zz15;
xor.b32 u,lo,0xe4320000;
mul.wide.u32 product,u,0xdeece66d; add.u64 product,product,720896;
shr.u64 product,product,32; cvt.u32.u64 w,product;
addc.u32 pa,xhi{col},0;
add.u32 s,pa,zz0; add.u32 s,s,w;
and.b32 k,s,2; setp.eq.u32 ev,k,0;
@ev or.b32 par,par,{1 << idx};
and.b32 k,s,1; sub.s32 bias,w,k; mad.lo.s32 bias,bias,0xcccccccd,u;
add.u32 bias,bias,0x48cd0000;""")
            for j in range(4):
                for k, reg in enumerate(("sa", "sb")):
                    h = 4 * j + 2 * k
                    if h >= bands:
                        emit(f"mov.u32 {reg},0;")
                        continue
                    emit(f"selp.u32 xx,zz{h},zz{h+1},ev;" if h + 1 < bands else f"mov.u32 xx,zz{h};")
                    emit(f"add.u32 {reg},pa,xx; xor.b32 {reg},{reg},0x5e434; mad.lo.s32 {reg},{reg},-969973431,bias;")
                emit(
                    "prmt.b32 frac,sa,sb,0x7632;\n"
                    "mov.b32 xx,0x48cd48cd; set.ge.u32.f16x2 c,frac,xx;\n"
                    f"lop3.b32 word{j},c,{0x10001 << idx},word{j},0xea;"
                )
    emit("mad.lo.u32 addr,tid,2,post_addr; st.shared.u16 [addr],par; mad.lo.u32 bandptr,tid,4,post_addr;")
    for i in range(4):
        emit(f"st.shared.u32 [bandptr+{(1 + 2 * i) * 2 * 128}],word{i};")
    t = t[:a] + "\n".join(s) + "\n" + t[q:]
    t = t.replace(".reg .u32 fresh,", ".reg .u32 zzz0,zzz1,fresh,")
    t = re.sub(
        r"ld\.shared\.v2\.u32 \{a0,a1\},(\[[^\]]+\]);",
        r"ld.shared.v2.u32 {a0,a1},\1; mov.u32 zzz0,a0; prmt.b32 a0,zzz0,a1,0x5410; prmt.b32 a1,zzz0,a1,0x7632;",
        t,
    )

    def _remap(match):
        start = int(match[1]) + int(match[3])
        return f"add.u32 zz,z_local,{start};" + match[2] + "mov.s32 gx,gx_tile;"

    t = re.sub(r"add\.u32 zz,z_local,(\d+);(.*?)add\.s32 gx,gx_tile,(\d+);", _remap, t, flags=re.S)
    program = _apply_transforms(t, 8, TAIL_MODE.split("_"))

    program = program.replace(
        ".reg .b64 product;",
        ".reg .b64 product; .reg .u32 phase_offset,phase_address;",
        1,
    )
    for row in range(4):
        base = 64 * row
        old = "\n".join(
            f"ld.shared.v4.u32 {{zz{j},zz{j+1},zz{j+2},zz{j+3}}},[pipe_read+{base+4*j}];"
            for j in range(0, 16, 4)
        )
        new = (
            f"ld.shared.u32 zz0,[pipe_read+{base}]; "
            f"ld.shared.u32 zz14,[pipe_read+{base+28}]; "
            f"ld.shared.u32 zz15,[pipe_read+{base+60}];"
        )
        where = program.index(old)
        end = program.find("ld.shared.v4.u32 {zz0,zz1,zz2,zz3},[pipe_read+", where + len(old))
        if end == -1:
            end = program.index("mad.lo.u32 addr,tid,2,post_addr;", where)
        chunk = program[where:end].replace(old, new, 1)
        chunk, m = re.subn(
            r"setp\.eq\.u32 ev,k,0;\n",
            lambda match: match[0]
            + f"selp.u32 phase_offset,{base},{base+32},ev; add.u32 phase_address,pipe_read,phase_offset;\n"
            + "ld.shared.v4.u32 {zz1,zz2,zz3,zz4},[phase_address];\n"
            + "ld.shared.v4.u32 {zz5,zz6,zz7,zz8},[phase_address+16];\n",
            chunk,
        )
        assert m == 4
        chunk, m = re.subn(
            r"selp\.u32 xx,zz(\d+),zz\d+,ev;",
            lambda match: f"mov.u32 xx,zz{int(match[1]) // 2 + 1};",
            chunk,
        )
        assert m == 7 * 4
        program = program[:where] + chunk + program[end:]
    return program
