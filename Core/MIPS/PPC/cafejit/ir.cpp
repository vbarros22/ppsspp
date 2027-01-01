#include "Core/MIPS/PPC/cafejit/ir.h"
#include <cassert>
#include <cstdio>
#include <cstring>

namespace cafejit {

// ---------------------------------------------------------------- semantica
uint32_t eval_op(Op op, uint32_t a, uint32_t b) {
    switch (op) {
    case Op::Add: return a + b;
    case Op::Sub: return a - b;
    case Op::Mul: return a * b;
    case Op::MulHU: return uint32_t((uint64_t(a) * b) >> 32);
    case Op::MulHS: return uint32_t((int64_t(int32_t(a)) * int32_t(b)) >> 32);
    case Op::DivU: return b ? a / b : ~0u;
    case Op::RemU: return b ? a % b : a;
    case Op::DivS:
        if (!b) return ~0u;
        return b == ~0u ? 0u - a : uint32_t(int32_t(a) / int32_t(b));
    case Op::RemS:
        if (!b) return a;
        return b == ~0u ? 0 : uint32_t(int32_t(a) % int32_t(b));
    case Op::And: return a & b;
    case Op::Or: return a | b;
    case Op::Xor: return a ^ b;
    case Op::Shl: return a << (b & 31);
    case Op::Shr: return a >> (b & 31);
    case Op::Sar: return uint32_t(int32_t(a) >> (b & 31));
    case Op::Rotr: b &= 31; return b ? (a >> b) | (a << (32 - b)) : a;
    case Op::Clz: return a ? uint32_t(__builtin_clz(a)) : 32;
    case Op::Bswap: return __builtin_bswap32(a);
    case Op::SExt8: return uint32_t(int32_t(int8_t(a)));
    case Op::SExt16: return uint32_t(int32_t(int16_t(a)));
    default: assert(!"op sem avaliacao"); return 0;
    }
}

bool eval_cond(Cond cc, uint32_t a, uint32_t b) {
    switch (cc) {
    case Cond::EQ: return a == b;
    case Cond::NE: return a != b;
    case Cond::LTU: return a < b;
    case Cond::GEU: return a >= b;
    case Cond::LTS: return int32_t(a) < int32_t(b);
    case Cond::GES: return int32_t(a) >= int32_t(b);
    }
    return false;
}

// ---------------------------------------------------------------- Value
Value Value::sar(Value n) const { return b_->bin(Op::Sar, *this, n); }
Value Value::sar(uint32_t n) const { return sar(b_->imm(n)); }
Value Value::rotr(Value n) const { return b_->bin(Op::Rotr, *this, n); }
Value Value::rotr(uint32_t n) const { return rotr(b_->imm(n)); }
Value Value::sext8() const { return b_->un(Op::SExt8, *this); }
Value Value::sext16() const { return b_->un(Op::SExt16, *this); }
Value Value::zext8() const { return *this & 0xFFu; }
Value Value::zext16() const { return *this & 0xFFFFu; }
Value Value::bits(unsigned lo, unsigned n) const {
    return (*this >> lo) & (n >= 32 ? ~0u : (1u << n) - 1);
}
#define CAFEJIT_CMP(name, CC)                                                       \
    Value Value::name(Value o) const { return b_->cmp(CC, *this, o); }              \
    Value Value::name(uint32_t o) const { return b_->cmp(CC, *this, b_->imm(o)); }
CAFEJIT_CMP(eq, Cond::EQ)
CAFEJIT_CMP(ne, Cond::NE)
CAFEJIT_CMP(ltu, Cond::LTU)
CAFEJIT_CMP(geu, Cond::GEU)
CAFEJIT_CMP(lts, Cond::LTS)
CAFEJIT_CMP(ges, Cond::GES)
#undef CAFEJIT_CMP

// ---------------------------------------------------------------- Builder
Value Builder::push(const Inst &i) {
    assert(!ended_ && "instrucao depois do fim do bloco");
    if (ended_) return Value(this, 0);
    blk_.ir.push_back(i);
    blk_.ir.back().tag = int16_t(tag_);
    return Value(this, int(blk_.ir.size()) - 1);
}
Value Builder::imm(uint32_t v) { Inst i; i.op = Op::Const; i.imm = v; return push(i); }
Value Builder::get(size_t off, uint8_t size) {
    assert(off < 32768 && "contexto maior que 32 KB");
    Inst i; i.op = Op::GetReg; i.imm = uint32_t(off); i.size = size; return push(i);
}
void Builder::set(size_t off, Value v, uint8_t size) {
    assert(off < 32768 && "contexto maior que 32 KB");
    Inst i; i.op = Op::SetReg; i.imm = uint32_t(off); i.size = size; i.a = int16_t(v.id()); push(i);
}
Value Builder::load(Value addr, uint8_t size) {
    Inst i; i.op = Op::Load; i.size = size; i.a = int16_t(addr.id()); return push(i);
}
void Builder::store(Value addr, Value v, uint8_t size) {
    Inst i; i.op = Op::Store; i.size = size; i.a = int16_t(addr.id()); i.b = int16_t(v.id()); push(i);
}
Value Builder::bin(Op op, Value a, Value b) {
    Inst i; i.op = op; i.a = int16_t(a.id()); i.b = int16_t(b.id()); return push(i);
}
Value Builder::un(Op op, Value a) { Inst i; i.op = op; i.a = int16_t(a.id()); return push(i); }
Value Builder::getf(size_t off) { Inst i; i.op = Op::GetF; i.imm = uint32_t(off); return push(i); }
void Builder::setf(size_t off, Value v) {
    Inst i; i.op = Op::SetF; i.imm = uint32_t(off); i.a = int16_t(v.id()); push(i);
}
Value Builder::cmp(Cond cc, Value a, Value b) {
    Inst i; i.op = Op::Cmp; i.cc = cc; i.a = int16_t(a.id()); i.b = int16_t(b.id()); return push(i);
}
Value Builder::select(Value cond, Value t, Value f) {
    Inst i; i.op = Op::Select; i.cc = Cond::NE;
    i.a = int16_t(cond.id()); i.b = int16_t(imm(0).id()); i.c = int16_t(t.id()); i.d = int16_t(f.id());
    return push(i);
}
Value Builder::add_carry(Value a, Value b) { return (a + b).ltu(a); }
Value Builder::add_overflow(Value a, Value b) {
    Value r = a + b;
    return ((a ^ r) & (b ^ r)) >> 31;
}
Value Builder::sub_overflow(Value a, Value b) {
    return ((a ^ b) & (a ^ (a - b))) >> 31;
}
Value Builder::call(HelperFn fn, Value a, Value b, Value c) {
    Inst i; i.op = Op::Call; i.fn = fn; i.a = int16_t(a.id()); i.b = int16_t(b.id()); i.c = int16_t(c.id());
    return push(i);
}
Value Builder::call(HelperFn fn) { Value z = imm(0); return call(fn, z, z, z); }
Value Builder::call(HelperFn fn, Value a) { Value z = imm(0); return call(fn, a, z, z); }
Value Builder::call(HelperFn fn, Value a, Value b) { return call(fn, a, b, imm(0)); }

void Builder::raw(const RawEffects &e) {
    Inst i; i.op = Op::Raw; i.imm = uint32_t(blk_.raws.size());
    blk_.raws.push_back(e);
    push(i);
}

// Todo bloco custa pelo menos 1 ciclo, senao um laco vazio nunca devolveria o controle.
static uint32_t at_least_one(uint32_t c) { return c ? (c > 32767 ? 32767 : c) : 1; }

void Builder::exit(uint32_t pc) {
    Inst i; i.op = Op::Exit; i.imm = pc; i.cycles = uint16_t(at_least_one(cycles_)); push(i); ended_ = true;
}
void Builder::exit_if(Value cond, uint32_t pc) {
    Inst i; i.op = Op::ExitIf; i.cc = Cond::NE; i.a = int16_t(cond.id()); i.b = int16_t(imm(0).id());
    i.imm = pc; i.cycles = uint16_t(at_least_one(cycles_)); push(i);
}
void Builder::exit_indirect(Value pc, uint32_t id) {
    Inst i; i.op = Op::ExitInd; i.a = int16_t(pc.id()); i.imm = id; i.cycles = uint16_t(at_least_one(cycles_)); push(i);
    ended_ = true;
}
void Builder::halt(uint32_t pc, uint16_t reason) {
    assert(reason && "halt precisa de um motivo diferente de zero");
    Inst i; i.op = Op::Exit; i.imm = pc; i.reason = reason ? reason : 1;
    i.cycles = uint16_t(at_least_one(cycles_)); push(i); ended_ = true;
}
bool Builder::full() const { return cycles_ >= max_insns_ || blk_.ir.size() > 1000; }

void Builder::mark_code(uint32_t pc, uint32_t len) {
    if (!marked_) { blk_.guest_lo = pc; blk_.guest_hi = pc + len; marked_ = true; return; }
    if (pc < blk_.guest_lo) blk_.guest_lo = pc;
    if (pc + len > blk_.guest_hi) blk_.guest_hi = pc + len;
}
// ---------------------------------------------------------------- otimizador
static bool is_binary(Op op) { return op >= Op::Add && op <= Op::Rotr; }
static bool is_unary(Op op) { return op >= Op::Clz && op <= Op::SExt16; }
static Cond negate(Cond c) {
    switch (c) {
    case Cond::EQ: return Cond::NE;
    case Cond::NE: return Cond::EQ;
    case Cond::LTU: return Cond::GEU;
    case Cond::GEU: return Cond::LTU;
    case Cond::LTS: return Cond::GES;
    default: return Cond::LTS;
    }
}

static bool overlaps(uint32_t a, uint32_t alen, uint32_t b, uint32_t blen) {
    return a < b + blen && b < a + alen;
}

int Optimizer::find(uint32_t off, uint8_t size, bool fp) const {
    if (!known_seen_.any(off, size)) return -1;
    for (const Known &k : known_)
        if (k.off == off && k.size == size && k.fp == fp) return k.value;
    return -1;
}
void Optimizer::learn(uint32_t off, uint8_t size, bool fp, int value) {
    known_.push_back({off, size, fp, value});
    known_seen_.mark(off, size);
}
void Optimizer::forget_known(uint32_t off, uint32_t len) {
    if (!known_seen_.any(off, len)) return;
    for (size_t k = 0; k < known_.size();) {
        if (overlaps(known_[k].off, known_[k].size, off, len)) { known_[k] = known_.back(); known_.pop_back(); }
        else ++k;
    }
}
void Optimizer::forget_all() {
    known_.clear();
    known_seen_.reset();
}

// Acrescenta a instrucao, ou devolve uma identica que ja' exista. So' para as puras: float fica
// de fora porque o modo de arredondamento pode mudar no meio do bloco.
int Optimizer::emit(const Inst &i) {
    bool pure = i.op == Op::Const || is_binary(i.op) || is_unary(i.op) || i.op == Op::Cmp ||
                i.op == Op::Select;
    if (pure) {
        uint32_t h = uint32_t(i.op) * 31 + uint32_t(i.cc);
        h = (h ^ uint32_t(i.a)) * 16777619u;
        h = (h ^ uint32_t(i.b)) * 16777619u;
        h = (h ^ uint32_t(i.c) * 7 ^ uint32_t(i.d) * 13 ^ i.imm) * 16777619u;
        // Uma posicao por chave: uma colisao so' faz perder a oportunidade.
        int32_t &slot = hash_[(h ^ h >> 15) & (hash_.size() - 1)];
        if (slot >= 0) {
            const Inst &o = out_[size_t(slot)];
            if (o.op == i.op && o.cc == i.cc && o.a == i.a && o.b == i.b && o.c == i.c && o.d == i.d && o.imm == i.imm)
                return slot;
        }
        slot = int32_t(out_.size());
    }
    out_.push_back(i);
    out_.back().tag = int16_t(tag_);
    return int(out_.size()) - 1;
}

void Optimizer::run(Block &blk, const OptimizeOptions &opt) {
    std::vector<Inst> &in = blk.ir;
    const bool mem_is_barrier = opt.mem_is_barrier;
    std::vector<Inst> &out = out_;
    std::vector<int> &map = map_;
    out.clear();
    forget_all();
    map.assign(in.size(), -1);
    hash_.assign(256, -1);

    auto is_const = [&](int v) { return out[size_t(v)].op == Op::Const; };
    auto cval = [&](int v) { return out[size_t(v)].imm; };
    auto make_const = [&](uint32_t v) { Inst i; i.op = Op::Const; i.imm = v; return emit(i); };

    bool stop = false;
    for (size_t n = 0; n < in.size() && !stop; ++n) {
        Inst i = in[n];
        tag_ = i.tag;
        if (i.a >= 0) i.a = int16_t(map[size_t(i.a)]);
        if (i.b >= 0) i.b = int16_t(map[size_t(i.b)]);
        if (i.c >= 0) i.c = int16_t(map[size_t(i.c)]);
        if (i.d >= 0) i.d = int16_t(map[size_t(i.d)]);

        // (x cc y) != 0  ->  usa a comparacao original diretamente
        if (i.op == Op::Cmp || i.op == Op::Select || i.op == Op::ExitIf) {
            while (is_const(i.b) && cval(i.b) == 0 && (i.cc == Cond::NE || i.cc == Cond::EQ) &&
                   out[size_t(i.a)].op == Op::Cmp) {
                const Inst c = out[size_t(i.a)];
                i.cc = i.cc == Cond::NE ? c.cc : negate(c.cc);
                i.a = c.a; i.b = c.b;
            }
        }

        if (is_unary(i.op) && is_const(i.a)) {
            map[n] = make_const(eval_op(i.op, cval(i.a), 0));
            continue;
        }
        if (is_binary(i.op)) {
            if (is_const(i.a) && is_const(i.b)) {
                map[n] = make_const(eval_op(i.op, cval(i.a), cval(i.b)));
                continue;
            }
            bool commutes = i.op == Op::Add || i.op == Op::Mul || i.op == Op::And ||
                            i.op == Op::Or || i.op == Op::Xor;
            if (commutes && is_const(i.a)) std::swap(i.a, i.b);
            if (i.op == Op::Sub && is_const(i.b)) {
                i.op = Op::Add;
                i.b = (int16_t)make_const(0u - cval(i.b));
            }
            if (is_const(i.b)) {
                uint32_t k = cval(i.b);
                bool shift = i.op >= Op::Shl && i.op <= Op::Rotr;
                if (shift && k > 31) { k &= 31; i.b = (int16_t)make_const(k); }
                // (x + c1) + c2 -> x + (c1 + c2)
                const Inst &l = out[size_t(i.a)];
                if (i.op == Op::Add && l.op == Op::Add && is_const(l.b)) {
                    uint32_t sum = k + cval(l.b);
                    i.a = l.a;
                    i.b = (int16_t)make_const(sum);
                    k = sum;
                }
                if (k == 0 && (shift || i.op == Op::Add || i.op == Op::Or || i.op == Op::Xor)) {
                    map[n] = i.a; continue;
                }
                if (k == 0 && (i.op == Op::And || i.op == Op::Mul)) {
                    map[n] = make_const(0); continue;
                }
                if ((k == 1 && (i.op == Op::Mul || i.op == Op::DivU)) ||
                    (k == ~0u && i.op == Op::And)) {
                    map[n] = i.a; continue;
                }
                if (k && !(k & (k - 1)) && (i.op == Op::Mul || i.op == Op::DivU)) {
                    i.op = i.op == Op::Mul ? Op::Shl : Op::Shr;
                    i.b = (int16_t)make_const(uint32_t(__builtin_ctz(k)));
                } else if (k && !(k & (k - 1)) && i.op == Op::RemU) {
                    i.op = Op::And;
                    i.b = (int16_t)make_const(k - 1);
                }
            }
        }

        switch (i.op) {
        case Op::Cmp:
            if (is_const(i.a) && is_const(i.b)) {
                map[n] = make_const(eval_cond(i.cc, cval(i.a), cval(i.b)));
                continue;
            }
            break;
        case Op::Select:
            if (i.c == i.d) { map[n] = i.c; continue; }
            if (is_const(i.a) && is_const(i.b)) {
                map[n] = eval_cond(i.cc, cval(i.a), cval(i.b)) ? i.c : i.d;
                continue;
            }
            break;
        case Op::ExitIf:
            if (is_const(i.a) && is_const(i.b)) {
                if (!eval_cond(i.cc, cval(i.a), cval(i.b))) continue;
                i.op = Op::Exit; i.a = i.b = -1;   // sempre sai: o resto e' inalcancavel
                stop = true;
            }
            break;
        case Op::GetReg: {
            int hit = find(i.imm, i.size, false);
            if (hit >= 0) { map[n] = hit; continue; }
            map[n] = emit(i);
            learn(i.imm, i.size, false, map[n]);
            continue;
        }
        case Op::SetReg: {
            if (find(i.imm, i.size, false) == i.a) continue;    // gravaria o que ja' esta' la'
            forget_known(i.imm, i.size);
            emit(i);
            int v = i.a;
            if (i.size != 4) {     // quem ler de volta ve o valor truncado
                Inst m; m.op = Op::And; m.a = i.a;
                uint32_t mask = i.size == 1 ? 0xFF : 0xFFFF;
                if (is_const(i.a)) v = make_const(cval(i.a) & mask);
                else { m.b = (int16_t)make_const(mask); v = emit(m); }
            }
            learn(i.imm, i.size, false, v);
            continue;
        }
        // Um valor inteiro e um float no mesmo lugar nao se misturam: passar de um tipo de
        // registrador para o outro exige mesmo ir pela memoria.
        case Op::GetF: {
            int hit = find(i.imm, 4, true);
            if (hit >= 0) { map[n] = hit; continue; }
            map[n] = emit(i);
            learn(i.imm, 4, true, map[n]);
            continue;
        }
        case Op::SetF: {
            if (find(i.imm, 4, true) == i.a) continue;
            forget_known(i.imm, 4);
            emit(i);
            learn(i.imm, 4, true, i.a);
            continue;
        }
        case Op::Call:
            forget_all();
            break;
        case Op::Load:
        case Op::Store:
            if (mem_is_barrier) forget_all();
            break;
        case Op::Raw: {
            const RawEffects &e = blk.raws[i.imm];
            if (e.barrier) { forget_all(); break; }
            for (const Range &r : e.writes) forget_known(r.off, r.len);
            break;
        }
        default: break;
        }
        map[n] = emit(i);
    }

    // De tras para frente: remove gravacoes sobrescritas e valores sem uso.
    std::vector<char> &used = used_;
    std::vector<Range> &overwritten = overwritten_;
    used.assign(out.size(), 0);
    overwritten.clear();
    over_seen_.reset();
    auto cover = [&](uint32_t off, uint32_t len) { overwritten.push_back({off, len}); over_seen_.mark(off, len); };
    for (size_t n = out.size(); n-- > 0;) {
        Inst &i = out[n];
        auto forget = [&](uint32_t off, uint32_t len) {       // alguem le esta faixa
            if (!over_seen_.any(off, len)) return;
            for (size_t k = 0; k < overwritten.size();) {
                if (overlaps(overwritten[k].off, overwritten[k].len, off, len)) {
                    overwritten[k] = overwritten.back();
                    overwritten.pop_back();
                } else ++k;
            }
        };
        if (i.op == Op::Call || (i.op == Op::Raw && blk.raws[i.imm].barrier) ||
            (mem_is_barrier && (i.op == Op::Load || i.op == Op::Store)))
            overwritten.clear(), over_seen_.reset();
        if (is_exit(i.op)) {
            // Quem sai le tudo, menos os temporarios. Em uma saida condicional, o que o
            // resto do bloco ja' provou sobre eles continua valendo.
            size_t kept = 0;
            for (auto &r : overwritten)
                for (const Range &t : opt.temps)
                    if (t.off <= r.off && r.off + r.len <= t.off + t.len) { overwritten[kept++] = r; break; }
            overwritten.resize(kept);
            if (i.op != Op::ExitIf)
                for (const Range &t : opt.temps) cover(t.off, t.len);
        }
        if (i.op == Op::Raw && !blk.raws[i.imm].barrier) {
            for (const Range &r : blk.raws[i.imm].writes) cover(r.off, r.len);
            for (const Range &r : blk.raws[i.imm].reads) forget(r.off, r.len);
        }
        bool keep = true;
        if (i.op == Op::SetReg || i.op == Op::SetF) {
            if (over_seen_.any(i.imm, i.size)) for (auto &r : overwritten)
                if (r.off <= i.imm && i.imm + i.size <= r.off + r.len) keep = false;
            if (keep) cover(i.imm, i.size);
        } else if (i.op != Op::Load && i.op != Op::Call && has_result(i.op) && !used[n]) {
            keep = false;
        } else if (i.op == Op::GetReg || i.op == Op::GetF) {
            forget(i.imm, i.size);
        }
        if (!keep) { i.op = Op::Nop; i.a = i.b = i.c = i.d = -1; continue; }
        for (int v : {i.a, i.b, i.c, i.d})
            if (v >= 0) used[size_t(v)] = 1;
    }

    // Compacta.
    std::vector<int> &final_id = map_;
    final_id.assign(out.size(), -1);
    in.clear();
    for (size_t n = 0; n < out.size(); ++n) {
        Inst &i = out[n];
        if (i.op == Op::Nop) continue;
        for (int16_t *v : {&i.a, &i.b, &i.c, &i.d})
            if (*v >= 0) *v = int16_t(final_id[size_t(*v)]);
        final_id[n] = int(in.size());
        in.push_back(i);
    }
}

// ---------------------------------------------------------------- listagem
std::string dump_ir(const Block &b) {
    static const char *names[] = {
        "nop", "const", "getreg", "setreg", "add", "sub", "mul", "mulhu", "mulhs", "divu", "divs",
        "remu", "rems", "and", "or", "xor", "shl", "shr", "sar", "rotr", "clz", "bswap", "sext8",
        "sext16", "cmp", "select", "load", "store", "call", "getf", "setf", "fadd", "fsub", "fmul", "fdiv", "fneg", "fabs", "raw", "exit_if", "exit", "exit_ind"};
    static const char *ccs[] = {"eq", "ne", "ltu", "geu", "lts", "ges"};
    char line[160];
    snprintf(line, sizeof line, "bloco %08X  guest [%08X, %08X)  %s\n", unsigned(b.pc),
             unsigned(b.guest_lo), unsigned(b.guest_hi), b.code ? "nativo" : "interpretado");
    std::string s = line;
    for (size_t n = 0; n < b.ir.size(); ++n) {
        const Inst &i = b.ir[n];
        if (has_result(i.op)) snprintf(line, sizeof line, "  v%-3u = %s", unsigned(n), names[int(i.op)]);
        else snprintf(line, sizeof line, "         %s", names[int(i.op)]);
        s += line;
        if (i.op == Op::Cmp || i.op == Op::Select || i.op == Op::ExitIf) { s += '.'; s += ccs[int(i.cc)]; }
        if (i.op == Op::GetReg || i.op == Op::SetReg || i.op == Op::Load || i.op == Op::Store) {
            snprintf(line, sizeof line, "%d", i.size * 8); s += line;
        }
        if (i.op == Op::GetReg || i.op == Op::SetReg || i.op == Op::GetF || i.op == Op::SetF) { snprintf(line, sizeof line, " [%u]", unsigned(i.imm)); s += line; }
        for (int v : {i.a, i.b, i.c, i.d})
            if (v >= 0) { snprintf(line, sizeof line, " v%d", v); s += line; }
        if (i.op == Op::Const) { snprintf(line, sizeof line, " 0x%X", unsigned(i.imm)); s += line; }
        if (i.op == Op::Exit || i.op == Op::ExitIf) { snprintf(line, sizeof line, " -> %08X", unsigned(i.imm)); s += line; }
        if (i.reason) { snprintf(line, sizeof line, " motivo %u", i.reason); s += line; }
        s += '\n';
    }
    return s;
}

} // namespace cafejit
