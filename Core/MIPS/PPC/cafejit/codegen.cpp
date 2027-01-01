#include "Core/MIPS/PPC/cafejit/codegen.h"
#include "Core/MIPS/PPC/cafejit/arch.h"
#if CAFEJIT_NATIVE
#include <cassert>

namespace cafejit {
using namespace ppc;

static bool s16(uint32_t v) { return int32_t(v) >= -32768 && int32_t(v) <= 32767; }

void Codegen::li(int r, uint32_t v) {
    if (s16(v)) { w(D(14, r, 0, int32_t(v))); return; }
    w(D(15, r, 0, int32_t(v >> 16)));
    if (v & 0xFFFF) w(D(24, r, r, int32_t(v & 0xFFFF)));
}

void Codegen::call(uint32_t fn) {
    int32_t dist = int32_t(fn - pc_of(here()));
    if (dist >= -0x2000000 && dist < 0x2000000) { w(B(pc_of(here()), fn) | 1); return; }
    li(0, fn);
    w(MTCTR(0));
    w(BCTRL);
}

uint32_t Codegen::bc_placeholder(bool when, int bit) {
    w(16u << 26 | (when ? 12u : 4u) << 21 | uint32_t(bit) << 16);
    return here() - 1;
}
void Codegen::bind(uint32_t at) {
    uint32_t dist = (here() - at) * 4;
    if (dist > 32764) { ok_ = false; return; }
    out[at] |= dist;
}

void Codegen::compare(Cond cc, int a, int b) {
    bool sign = cc == Cond::LTS || cc == Cond::GES;
    bool eq = cc == Cond::EQ || cc == Cond::NE;
    int ra = use(a, 3);
    if (is_const(b)) {
        uint32_t k = cval(b);
        if ((sign || eq) && s16(k)) { w(D(11, 0, ra, int32_t(k))); return; }
        if (!sign && k <= 0xFFFF) { w(D(10, 0, ra, int32_t(k))); return; }
    }
    w(X(sign ? 0 : 32, 0, ra, use(b, 4)));
}
void Codegen::branch_cond(Cond cc, bool *when, int *bit) {
    *when = cc == Cond::EQ || cc == Cond::LTU || cc == Cond::LTS;
    *bit = (cc == Cond::EQ || cc == Cond::NE) ? 2 : 0;
}

// ---------------------------------------------------------------- alocacao
// O bloco e' linear, entao uma varredura basta. Constantes nao ocupam
// registrador: sao rematerializadas no uso.
int Codegen::use(int v, int scratch) {
    if (is_const(v)) { li(scratch, cval(v)); return scratch; }
    Loc &l = loc_[size_t(v)];
    if (l.reg >= 0) return l.reg;
    assert(l.slot >= 0);
    w(D(is_float(blk_->ir[size_t(v)].op) ? 48 : 32, scratch, 1, 8 + l.slot * 4));
    return scratch;
}

void Codegen::release(size_t n) {
    const Inst &i = blk_->ir[n];
    for (int v : {i.a, i.b, i.c, i.d}) {
        if (v < 0 || last_[size_t(v)] != int(n)) continue;
        Loc &l = loc_[size_t(v)];
        if (l.reg >= 0) owner_[is_float(blk_->ir[size_t(v)].op)][l.reg] = -1;
        if (l.slot >= 0) free_slots_.push_back(l.slot);
        l = Loc{};
    }
}

// Escolhe o registrador do resultado. Pode coincidir com o de um operando que
// morre aqui: quem gera mais de uma instrucao so' escreve no destino no final.
int Codegen::def(size_t n) {
    release(n);
    if (last_[n] < 0) return 0;          // resultado sem uso (Load/Call): vai para r0
    const bool saved = crosses_[n] != 0, fp = is_float(blk_->ir[n].op);
    int *owner = owner_[fp];
    // Volateis primeiro; os que sobrevivem a chamadas ficam para quem precisa deles.
    const int lo = fp ? 4 : 7, vol_end = fp ? 13 : 12, hi = fp ? 25 : 26;
    int pick = -1;
    if (!saved)
        for (int r = lo; r <= vol_end && pick < 0; ++r) if (owner[r] < 0) pick = r;
    for (int r = 14; r <= hi && pick < 0; ++r) if (owner[r] < 0) pick = r;
    if (pick < 0) {                      // despeja quem sera' usado mais tarde
        int far = -1;
        for (int r = saved ? 14 : lo; r <= hi; ++r) {
            if (r == 13 && !fp) continue;
            if (last_[size_t(owner[r])] > far) { far = last_[size_t(owner[r])]; pick = r; }
        }
        int16_t slot;
        if (!free_slots_.empty()) { slot = free_slots_.back(); free_slots_.pop_back(); }
        else slot = int16_t(next_slot_++);
        if (slot >= kSpillSlots) { ok_ = false; slot = 0; }
        ++spills;
        w(D(fp ? 52 : 36, pick, 1, 8 + slot * 4));
        Loc &v = loc_[size_t(owner[pick])];
        v.reg = -1; v.slot = slot;
    }
    owner[pick] = int(n);
    loc_[n].reg = int8_t(pick);
    return pick;
}

// ---------------------------------------------------------------- aritmetica
void Codegen::binary(size_t n, const Inst &i) {
    int a = use(i.a, 3);
    if (is_const(i.b)) {
        uint32_t k = cval(i.b);
        switch (i.op) {
        case Op::Add: {
            int d = def(n);
            if (s16(k)) { w(D(14, d, a, int32_t(k))); return; }
            int32_t lo = int16_t(k);
            uint32_t hi = (k - uint32_t(lo)) >> 16;
            if (lo) { w(D(15, 3, a, int32_t(hi))); w(D(14, d, 3, lo)); }
            else w(D(15, d, a, int32_t(hi)));
            return;
        }
        case Op::Mul:
            if (s16(k)) { w(D(7, def(n), a, int32_t(k))); return; }
            break;
        case Op::And: {
            if (k <= 0xFFFF) { w(D(28, a, def(n), int32_t(k))); return; }
            if (!(k & 0xFFFF)) { w(D(29, a, def(n), int32_t(k >> 16))); return; }
            if (k == ~0u) { mr(def(n), a); return; }
            // Mascara continua (inclusive dando a volta) cabe em um rlwinm.
            for (int inv = 0; inv < 2; ++inv) {
                uint32_t m = inv ? ~k : k;
                int mb = __builtin_clz(m), me = 31 - __builtin_ctz(m);
                uint32_t run = uint32_t(0xFFFFFFFFu >> mb) & uint32_t(0xFFFFFFFFu << (31 - me));
                if (run != m) continue;
                if (inv) { int t = mb; mb = (me + 1) & 31; me = (t + 31) & 31; }
                w(rlw(21, def(n), a, 0, mb, me));
                return;
            }
            break;
        }
        case Op::Or:
        case Op::Xor: {
            int d = def(n), lo = i.op == Op::Or ? 24 : 26;
            int src = a;
            if (k >> 16) { int t = (k & 0xFFFF) ? 3 : d; w(D(lo + 1, src, t, int32_t(k >> 16))); src = t; }
            if (k & 0xFFFF) w(D(lo, src, d, int32_t(k & 0xFFFF)));
            if (!k) mr(d, a);
            return;
        }
        case Op::Shl: w(rlw(21, def(n), a, int(k & 31), 0, 31 - int(k & 31))); return;
        case Op::Shr: k &= 31; w(rlw(21, def(n), a, int((32 - k) & 31), int(k), 31)); return;
        case Op::Sar: w(X(824, a, def(n), int(k & 31))); return;
        case Op::Rotr: w(rlw(21, def(n), a, int((32 - k) & 31), 0, 31)); return;
        case Op::DivU:
            if (k) { int b = use(i.b, 4); w(X(459, def(n), a, b)); return; }
            break;
        default: break;
        }
    }
    int b = use(i.b, 4);
    int d = def(n);
    switch (i.op) {
    case Op::Add: w(X(266, d, a, b)); break;
    case Op::Sub: w(X(40, d, b, a)); break;             // subf d = a - b
    case Op::Mul: w(X(235, d, a, b)); break;
    case Op::MulHU: w(X(11, d, a, b)); break;
    case Op::MulHS: w(X(75, d, a, b)); break;
    case Op::And: w(X(28, a, d, b)); break;
    case Op::Or: w(X(444, a, d, b)); break;
    case Op::Xor: w(X(316, a, d, b)); break;
    case Op::Shl: case Op::Shr: case Op::Sar:
        w(rlw(21, 0, b, 0, 27, 31));                    // slw/srw usam 6 bits; queremos 5
        w(X(i.op == Op::Shl ? 24 : i.op == Op::Shr ? 536 : 792, a, d, 0));
        break;
    case Op::Rotr:
        w(D(8, 0, b, 32));                              // subfic r0 = 32 - b
        w(rlw(23, d, a, 0, 0, 31));
        break;
    case Op::DivU: {
        w(X(459, 0, a, b));
        w(D(11, 0, b, 0));
        uint32_t skip = bc_placeholder(false, 2);
        w(D(14, 0, 0, -1));
        bind(skip);
        mr(d, 0);
        break;
    }
    case Op::RemU:                                      // b == 0: 0 * q = 0, sobra a
        w(X(459, 0, a, b));
        w(X(235, 0, 0, b));
        w(X(40, d, 0, a));
        break;
    case Op::DivS:
    case Op::RemS: {
        bool div = i.op == Op::DivS;
        w(D(11, 0, b, -1));
        uint32_t minus1 = bc_placeholder(true, 2);
        w(D(11, 0, b, 0));
        uint32_t zero = bc_placeholder(true, 2);
        w(X(491, 0, a, b));
        if (!div) { w(X(235, 0, 0, b)); w(X(40, 0, 0, a)); }
        uint32_t end1 = here(); w(18u << 26);
        bind(minus1);
        if (div) w(X(104, 0, a, 0)); else w(D(14, 0, 0, 0));
        uint32_t end2 = here(); w(18u << 26);
        bind(zero);
        if (div) w(D(14, 0, 0, -1)); else mr(0, a);
        bind(end1); bind(end2);
        mr(d, 0);
        break;
    }
    default: assert(!"op binaria desconhecida");
    }
}

// ---------------------------------------------------------------- memoria
// Endereco do guest -> deslocamento dentro da RAM.
int Codegen::ram_offset(int addr, int scratch) {
    uint32_t k = 0u - t_.ram_start;
    if (!k) return addr;
    int32_t lo = int16_t(k);
    uint32_t hi = (k - uint32_t(lo)) >> 16;
    if (hi & 0xFFFF) { w(D(15, scratch, addr, int32_t(hi))); addr = scratch; }
    if (lo) w(D(14, scratch, addr, lo));
    return scratch;
}

void Codegen::load(size_t n, const Inst &i) {
    bool little = t_.little;
    int xo = i.size == 1 ? 87 : i.size == 2 ? (little ? 790 : 279) : (little ? 534 : 23);
    if (t_.raw) { int off = use(i.a, 4); w(X(xo, def(n), 30, off)); return; }
    int addr = use(i.a, 3);
    int off = ram_offset(addr, 4);
    w(X(32, 0, off, 29));                               // cmplw off, limite
    Cold c{};
    c.kind = Cold::Load; c.addr = addr; c.size = i.size; c.inst = n;
    c.at = bc_placeholder(false, 0);                    // off >= limite: caminho lento
    // def() pode despejar um valor; isso precisa valer nos dois caminhos, e vale:
    // o stw abaixo vem depois do desvio, entao o refazemos antes dele se preciso.
    size_t before = out.size();
    int d = def(n);
    if (out.size() != before) {                         // move o despejo para antes do cmplw
        uint32_t spill = out.back();
        out.pop_back();
        out.insert(out.begin() + long(c.at) - 1, spill);
        c.at++;
    }
    w(X(xo, d, 30, off));
    c.dst = d; c.back = here();
    cold_.push_back(c);
}

void Codegen::store(size_t n, const Inst &i) {
    bool little = t_.little;
    int xo = i.size == 1 ? 215 : i.size == 2 ? (little ? 918 : 407) : (little ? 662 : 151);
    if (t_.raw) { int off = use(i.a, 3); w(X(xo, use(i.b, 4), 30, off)); release(n); return; }
    int addr = use(i.a, 3);
    int val = use(i.b, 4);
    int off = ram_offset(addr, 6);
    Cold c{};
    c.kind = Cold::Store; c.addr = addr; c.val = val; c.size = i.size; c.inst = n;
    w(X(32, 0, off, 29));
    c.at = bc_placeholder(false, 0);
    Cold smc = c;
    if (t_.page_map) {                           // a pagina contem codigo traduzido?
        uint32_t map = t_.page_map;
        int32_t lo = int16_t(map);
        w(rlw(21, 5, off, 32 - int(kPageBits), int(kPageBits), 31));
        w(D(15, 5, 5, int32_t((map - uint32_t(lo)) >> 16)));
        w(D(34, 5, 5, lo));
        w(D(11, 0, 5, 0));
        smc.at = bc_placeholder(false, 2);
    }
    w(X(xo, val, 30, off));
    c.back = smc.back = here();
    cold_.push_back(c);
    if (t_.page_map) cold_.push_back(smc);
    release(n);
}

// ---------------------------------------------------------------- saidas
void Codegen::static_exit(const Inst &i) {
    w(D(13, 28, 28, -int32_t(i.cycles)));               // addic. ciclos
    if (i.reason) {
        li(3, i.imm);
        w(D(14, 4, 0, int16_t(i.reason)));
        branch_to(t_.exit_reason);
        return;
    }
    uint32_t over = bc_placeholder(false, 1);           // ciclos <= 0
    Block::Link l{i.imm, here(), 0, false};
    w(18u << 26 | 4);                                   // religado quando o alvo existir
    bind(over);
    l.stub = here();
    li(3, i.imm);
    branch_to(t_.exit_zero);
    links.push_back(l);
}

void Codegen::cold_paths() {
    for (size_t k = 0; k < cold_.size(); ++k) {
        const Cold c = cold_[k];
        bind(c.at);
        if (c.kind == Cold::Exit) { static_exit(blk_->ir[c.inst]); continue; }
        if (c.kind == Cold::Store) mr(6, c.val);        // val pode estar em r4
        mr(4, c.addr);
        li(5, c.size);
        li(3, t_.jit);
        if (c.kind == Cold::Load) {
            call(t_.slow_read);
            mr(c.dst, 3);
        } else {
            call(t_.slow_write);
        }
        w(B(here() * 4, c.back * 4));
    }
}

// ---------------------------------------------------------------- bloco
bool Codegen::clobbers(const Inst &i) const {
    if (i.op == Op::Call) return true;
    if (i.op == Op::Raw) return blk_->raws[i.imm].clobbers;
    return !t_.raw && (i.op == Op::Load || i.op == Op::Store);
}

// O hospedeiro registra efeitos ao emitir (saidas, por exemplo), entao um bloco grande
// demais precisa ser recusado antes da primeira palavra.
bool Codegen::fits() const {
    std::vector<int> &ends = ends_;
    ends.assign(blk_->ir.size() + 1, 0);
    int live = 0;
    for (size_t n = 0; n < blk_->ir.size(); ++n) {
        live -= ends[n];
        if (blk_->ir[n].op == Op::Const || last_[n] < 0) continue;
        ++ends[size_t(last_[n])];
        if (++live > kSpillSlots) return false;
    }
    return true;
}

bool Codegen::run(const Target &t, Block &blk, uint32_t address) {
    t_ = t; blk_ = &blk; addr_ = address;
    ok_ = true; spills = 0; next_slot_ = 0;
    out.clear(); links.clear(); tags.clear(); cold_.clear(); free_slots_.clear();
    const auto &ir = blk_->ir;
    loc_.assign(ir.size(), Loc{});
    last_.assign(ir.size(), -1);
    crosses_.assign(ir.size(), 0);
    for (auto &file : owner_) for (int &o : file) o = -1;

    std::vector<int> &last_call = last_call_;           // ultima chamada antes de cada ponto
    last_call.assign(ir.size(), -1);
    int lc = -1;
    for (size_t n = 0; n < ir.size(); ++n) {
        const Inst &i = ir[n];
        last_call[n] = lc;
        for (int v : {i.a, i.b, i.c, i.d}) if (v >= 0) last_[size_t(v)] = int(n);
        if (clobbers(i)) lc = int(n);
    }
    for (size_t n = 0; n < ir.size(); ++n)
        if (last_[n] >= 0) crosses_[n] = last_call[size_t(last_[n])] > int(n);

    if (ir.size() > kMaxInsts || !fits()) return false;

    for (size_t n = 0; n < ir.size() && ok_; ++n) {
        const Inst &i = ir[n];
        if (i.tag >= 0 && (tags.empty() || tags.back().first != i.tag)) tags.push_back({i.tag, here()});
        switch (i.op) {
        case Op::Nop: case Op::Const: break;
        case Op::GetReg:
            w(D(i.size == 4 ? 32 : i.size == 2 ? 40 : 34, def(n), 31, int32_t(i.imm)));
            break;
        case Op::SetReg:
            w(D(i.size == 4 ? 36 : i.size == 2 ? 44 : 38, use(i.a, 3), 31, int32_t(i.imm)));
            release(n);
            break;
        case Op::GetF: w(D(48, def(n), 31, int32_t(i.imm))); break;
        case Op::SetF: w(D(52, use(i.a, 0), 31, int32_t(i.imm))); release(n); break;
        case Op::FAdd: case Op::FSub: case Op::FDiv: {
            int a = use(i.a, 0), b = use(i.b, 1);
            int xo = i.op == Op::FAdd ? 21 : i.op == Op::FSub ? 20 : 18;
            w(59u << 26 | uint32_t(def(n)) << 21 | uint32_t(a) << 16 | uint32_t(b) << 11 | uint32_t(xo) << 1);
            break;
        }
        case Op::FMul: {
            int a = use(i.a, 0), b = use(i.b, 1);
            w(59u << 26 | uint32_t(def(n)) << 21 | uint32_t(a) << 16 | uint32_t(b) << 6 | 25u << 1);
            break;
        }
        case Op::FNeg: case Op::FAbs: {
            int a = use(i.a, 0);
            w(63u << 26 | uint32_t(def(n)) << 21 | uint32_t(a) << 11 | (i.op == Op::FNeg ? 40u : 264u) << 1);
            break;
        }
        case Op::Clz: { int a = use(i.a, 3); w(X(26, a, def(n), 0)); break; }
        case Op::SExt8: { int a = use(i.a, 3); w(X(954, a, def(n), 0)); break; }
        case Op::SExt16: { int a = use(i.a, 3); w(X(922, a, def(n), 0)); break; }
        case Op::Bswap: {
            int a = use(i.a, 3);
            w(rlw(21, 0, a, 8, 0, 31));
            w(rlw(20, 0, a, 24, 0, 7));
            w(rlw(20, 0, a, 24, 16, 23));
            mr(def(n), 0);
            break;
        }
        case Op::Cmp: {                                 // sem desvios
            if (i.cc == Cond::EQ || i.cc == Cond::NE) {
                int a = use(i.a, 3), b = use(i.b, 4);
                w(X(316, a, 3, b));
                int d = def(n);
                if (i.cc == Cond::EQ) { w(X(26, 3, 3, 0)); w(rlw(21, d, 3, 27, 5, 31)); }
                else { w(D(12, 0, 3, -1)); w(X(136, d, 0, 3)); }
                break;
            }
            int a = use(i.a, 3), b = use(i.b, 4);
            if (i.cc == Cond::LTS || i.cc == Cond::GES) {
                w(D(27, a, 3, int32_t(0x8000))); w(D(27, b, 4, int32_t(0x8000)));
                a = 3; b = 4;
            }
            w(X(8, 3, b, a));                           // subfc: CA = (a >= b)
            w(X(136, 3, 3, 3));                         // subfe: CA - 1
            int d = def(n);
            if (i.cc == Cond::LTU || i.cc == Cond::LTS) w(X(104, d, 3, 0));
            else w(D(14, d, 3, 1));
            break;
        }
        case Op::Select: {
            compare(i.cc, i.a, i.b);
            int t = use(i.c, 5), f = use(i.d, 6);
            int d = def(n);
            bool when; int bit;
            branch_cond(i.cc, &when, &bit);
            if (d == f) {
                uint32_t s = bc_placeholder(!when, bit); mr(d, t); bind(s);
            } else {
                mr(d, t);
                uint32_t s = bc_placeholder(when, bit); mr(d, f); bind(s);
            }
            break;
        }
        case Op::Load: load(n, i); break;
        case Op::Store: store(n, i); break;
        case Op::Call: {
            // Argumentos vem de r7+ (ou sao recarregados), entao nao ha' conflito.
            mr(4, use(i.a, 4)); mr(5, use(i.b, 5)); mr(6, use(i.c, 6));
            mr(3, 31);
            call(uint32_t(reinterpret_cast<uintptr_t>(i.fn)));
            mr(def(n), 3);
            break;
        }
        case Op::ExitIf: {
            compare(i.cc, i.a, i.b);
            bool when; int bit;
            branch_cond(i.cc, &when, &bit);
            if (t_.raw) {
                uint32_t skip = bc_placeholder(!when, bit);
                t_.raw->emit_raw(i.imm, addr_, out);
                bind(skip);
                release(n);
                break;
            }
            Cold c{};
            c.kind = Cold::Exit; c.inst = n;
            c.at = bc_placeholder(when, bit);
            cold_.push_back(c);
            release(n);
            break;
        }
        case Op::Exit:
            if (t_.raw) t_.raw->emit_raw(i.imm, addr_, out); else static_exit(i);
            break;
        case Op::Raw: t_.raw->emit_raw(blk_->raws[i.imm].id, addr_, out); break;
        case Op::ExitInd:
            mr(3, use(i.a, 3));
            if (t_.raw) { t_.raw->emit_raw(i.imm, addr_, out); break; }
            w(D(13, 28, 28, -int32_t(i.cycles)));
            branch_to(t_.indirect);
            break;
        default: binary(n, i); break;
        }
    }
    if (ok_) cold_paths();
    return ok_;
}

} // namespace cafejit
#endif
