// CafeJIT - representacao intermediaria (IR) e Builder.
//
// Um bloco e' uma sequencia linear de instrucoes em SSA: cada instrucao que
// produz resultado vira um Value, e nao existe desvio interno. O fluxo de
// controle acontece so' pelas saidas (exit, exit_if, exit_indirect, halt).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cafejit {

class Jit;
class Builder;

// Funcao C++ chamavel pelo codigo gerado. Recebe sempre o contexto do guest.
using HelperFn = uint32_t (*)(void *ctx, uint32_t a, uint32_t b, uint32_t c);

enum class Op : uint8_t {
    Nop, Const, GetReg, SetReg,
    Add, Sub, Mul, MulHU, MulHS, DivU, DivS, RemU, RemS,
    And, Or, Xor, Shl, Shr, Sar, Rotr,
    Clz, Bswap, SExt8, SExt16,
    Cmp,       // d = (a cc b) ? 1 : 0
    Select,    // r = (a cc b) ? c : d
    Load, Store, Call,
    // Precisao simples, em registradores de float. So' o gerador nativo as conhece.
    GetF, SetF, FAdd, FSub, FMul, FDiv, FNeg, FAbs,
    Raw,       // codigo emitido pelo hospedeiro (modo embutido); imm = indice em Block::raws
    ExitIf,    // se (a cc b) sai para imm
    Exit, ExitInd,
};

enum class Cond : uint8_t { EQ, NE, LTU, GEU, LTS, GES };

// Pequena de proposito (28 bytes no Wii U): e' copiada o tempo todo.
constexpr size_t kMaxInsts = 30000;
struct Inst {
    Op op = Op::Nop;
    Cond cc = Cond::EQ;
    uint8_t size = 4;          // GetReg/SetReg/Load/Store: 1, 2 ou 4 bytes
    uint16_t reason = 0;       // saidas: != 0 devolve o controle ao seu programa
    uint16_t cycles = 0;       // ciclos do guest acumulados ate' esta saida
    int16_t a = -1, b = -1, c = -1, d = -1;
    uint32_t imm = 0;          // constante, offset no contexto ou PC de destino
    HelperFn fn = nullptr;
    int16_t tag = -1;          // de qual instrucao de origem veio (modo embutido)
};

inline bool has_result(Op op) {
    return op != Op::Nop && op != Op::SetReg && op != Op::Store && op != Op::SetF && op != Op::Raw &&
           op < Op::ExitIf;
}
inline bool is_float(Op op) { return op >= Op::GetF && op <= Op::FAbs; }
inline bool is_exit(Op op) { return op >= Op::ExitIf; }

// Resultado de uma operacao de 32 bits. Use como se fosse um uint32_t.
class Value {
public:
    Value() = default;
    Value(Builder *b, int id) : b_(b), id_(id) {}
    int id() const { return id_; }
    Builder *builder() const { return b_; }

    Value sar(Value n) const;       // deslocamento aritmetico
    Value sar(uint32_t n) const;
    Value rotr(Value n) const;
    Value rotr(uint32_t n) const;
    Value sext8() const;
    Value sext16() const;
    Value zext8() const;
    Value zext16() const;
    Value bits(unsigned lo, unsigned count) const;   // extrai um campo

    Value eq(Value o) const;  Value eq(uint32_t o) const;
    Value ne(Value o) const;  Value ne(uint32_t o) const;
    Value ltu(Value o) const; Value ltu(uint32_t o) const;
    Value lts(Value o) const; Value lts(uint32_t o) const;
    Value geu(Value o) const; Value geu(uint32_t o) const;
    Value ges(Value o) const; Value ges(uint32_t o) const;

private:
    Builder *b_ = nullptr;
    int id_ = -1;
};

struct Range { uint32_t off, len; };

// Lista curta sem alocacao: blocos sao compilados no meio do jogo.
struct RangeList {
    Range r[5];
    uint32_t n = 0;
    void add(uint32_t off, uint32_t len) { if (n < 5) r[n++] = {off, len}; }
    const Range *begin() const { return r; }
    const Range *end() const { return r + n; }
};

// O que um Raw le e grava no contexto. Uma gravacao condicional conta tambem como leitura.
struct RawEffects {
    uint32_t id = 0;               // devolvido ao hospedeiro na hora de emitir
    bool barrier = true;           // pode tocar em qualquer registrador do guest
    bool clobbers = true;          // usa registradores volateis ou chama funcoes
    RangeList reads, writes;
};

struct Block {
    uint32_t pc = 0;
    uint32_t guest_lo = 0, guest_hi = 0;   // faixa de codigo guest lida [lo, hi)
    std::vector<Inst> ir;
    std::vector<RawEffects> raws;

    struct Link { uint32_t target, branch, stub; bool linked; };
    std::vector<Link> links;
    uint32_t *code = nullptr;              // nullptr: roda pelo interpretador
    uint32_t words = 0;
    bool dead = false;
};

class Builder {
public:
    Builder(Jit *jit, Block &blk, uint32_t max_insns)
        : jit_(jit), blk_(blk), max_insns_(max_insns) {}

    // --- valores e registradores do guest (offsets dentro do seu contexto) ---
    Value imm(uint32_t v);
    Value get32(size_t off) { return get(off, 4); }
    Value get16(size_t off) { return get(off, 2); }
    Value get8(size_t off) { return get(off, 1); }
    void set32(size_t off, Value v) { set(off, v, 4); }
    void set16(size_t off, Value v) { set(off, v, 2); }
    void set8(size_t off, Value v) { set(off, v, 1); }
    void set32(size_t off, uint32_t v) { set(off, imm(v), 4); }
    void set16(size_t off, uint32_t v) { set(off, imm(v), 2); }
    void set8(size_t off, uint32_t v) { set(off, imm(v), 1); }

    // --- memoria do guest; o resultado vem estendido com zeros ---
    Value load8(Value addr) { return load(addr, 1); }
    Value load16(Value addr) { return load(addr, 2); }
    Value load32(Value addr) { return load(addr, 4); }
    void store8(Value addr, Value v) { store(addr, v, 1); }
    void store16(Value addr, Value v) { store(addr, v, 2); }
    void store32(Value addr, Value v) { store(addr, v, 4); }

    // --- aritmetica extra ---
    Value mulhu(Value a, Value b) { return bin(Op::MulHU, a, b); }
    Value mulhs(Value a, Value b) { return bin(Op::MulHS, a, b); }
    Value divs(Value a, Value b) { return bin(Op::DivS, a, b); }
    Value rems(Value a, Value b) { return bin(Op::RemS, a, b); }
    Value clz(Value a) { return un(Op::Clz, a); }
    Value bswap(Value a) { return un(Op::Bswap, a); }
    Value select(Value cond, Value t, Value f);
    Value add_carry(Value a, Value b);      // 1 se a+b estourou sem sinal
    Value add_overflow(Value a, Value b);   // 1 se a+b estourou com sinal
    Value sub_overflow(Value a, Value b);

    // --- chama uma funcao C++ sua ---
    Value call(HelperFn fn);
    Value call(HelperFn fn, Value a);
    Value call(HelperFn fn, Value a, Value b);
    Value call(HelperFn fn, Value a, Value b, Value c);

    // --- modo embutido: o hospedeiro emite esta parte ---
    void raw(const RawEffects &e);
    void tag(int32_t t) { tag_ = t; }

    // --- fim do bloco ---
    void exit(uint32_t pc);                     // salto direto
    void exit_if(Value cond, uint32_t pc);      // saida lateral
    void exit_indirect(Value pc, uint32_t id = 0);   // salto para endereco calculado
    void halt(uint32_t pc, uint16_t reason);    // devolve o controle, reason != 0
    bool ended() const { return ended_; }

    // --- apoio ao frontend ---
    void cycles(uint32_t n) { cycles_ += n; }
    uint32_t fetch8(uint32_t pc) { return fetch(pc, 1); }
    uint32_t fetch16(uint32_t pc) { return fetch(pc, 2); }
    uint32_t fetch32(uint32_t pc) { return fetch(pc, 4); }
    void mark_code(uint32_t pc, uint32_t len);  // se voce le o codigo por conta propria
    uint32_t max_insns() const { return max_insns_; }
    bool full() const;                          // hora de encerrar o bloco
    Jit &jit() { return *jit_; }

    Value bin(Op op, Value a, Value b);
    Value un(Op op, Value a);

    // --- float de 32 bits (somente modo embutido, por enquanto) ---
    Value getf(size_t off);
    void setf(size_t off, Value v);
    Value cmp(Cond cc, Value a, Value b);

private:
    friend class Jit;
    Value get(size_t off, uint8_t size);
    void set(size_t off, Value v, uint8_t size);
    Value load(Value addr, uint8_t size);
    void store(Value addr, Value v, uint8_t size);
    uint32_t fetch(uint32_t pc, int size);
    Value push(const Inst &i);

    Jit *jit_;
    Block &blk_;
    uint32_t max_insns_;
    uint32_t cycles_ = 0;
    int32_t tag_ = -1;
    bool ended_ = false;
    bool marked_ = false;
};

#define CAFEJIT_BINOP(sym, OP)                                                             \
    inline Value operator sym(Value a, Value b) { return a.builder()->bin(OP, a, b); }     \
    inline Value operator sym(Value a, uint32_t b) {                                       \
        return a.builder()->bin(OP, a, a.builder()->imm(b));                               \
    }
CAFEJIT_BINOP(+, Op::Add)
CAFEJIT_BINOP(-, Op::Sub)
CAFEJIT_BINOP(*, Op::Mul)
CAFEJIT_BINOP(/, Op::DivU)
CAFEJIT_BINOP(%, Op::RemU)
CAFEJIT_BINOP(&, Op::And)
CAFEJIT_BINOP(|, Op::Or)
CAFEJIT_BINOP(^, Op::Xor)
CAFEJIT_BINOP(<<, Op::Shl)
CAFEJIT_BINOP(>>, Op::Shr)
#undef CAFEJIT_BINOP
inline Value operator~(Value a) { return a ^ 0xFFFFFFFFu; }

// Semantica unica das operacoes, usada pelo otimizador e pelo interpretador.
// Divisao por zero tem resultado definido: quociente = ~0, resto = dividendo.
uint32_t eval_op(Op op, uint32_t a, uint32_t b);
bool eval_cond(Cond cc, uint32_t a, uint32_t b);

struct OptimizeOptions {
    bool mem_is_barrier = false;
    RangeList temps;               // partes do contexto que ninguem le depois de uma saida
};

// Guarde um Optimizer entre blocos: ele reaproveita a memoria de trabalho.
class Optimizer {
public:
    void run(Block &b, const OptimizeOptions &opt);

private:
    struct Known { uint32_t off; uint8_t size; bool fp; int value; };
    // Responde rapido "nada se sabe sobre estas palavras do contexto", o caso mais comum.
    class Seen {
    public:
        void reset() {
            if (stamp_.empty()) stamp_.assign(32768 / 4, 0);
            if (++now_ == 0) { stamp_.assign(stamp_.size(), 0); now_ = 1; }
        }
        bool any(uint32_t off, uint32_t len) const {
            for (uint32_t w = off / 4; w <= (off + len - 1) / 4; ++w) if (stamp_[w] == now_) return true;
            return false;
        }
        void mark(uint32_t off, uint32_t len) {
            for (uint32_t w = off / 4; w <= (off + len - 1) / 4; ++w) stamp_[w] = now_;
        }
    private:
        std::vector<uint32_t> stamp_;
        uint32_t now_ = 0;
    };
    int emit(const Inst &i);
    int find(uint32_t off, uint8_t size, bool fp) const;
    void learn(uint32_t off, uint8_t size, bool fp, int value);
    void forget_known(uint32_t off, uint32_t len);
    void forget_all();
    Seen known_seen_, over_seen_;
    std::vector<Inst> out_;
    std::vector<int> map_;
    std::vector<Known> known_;
    std::vector<Range> overwritten_;
    std::vector<char> used_;
    std::vector<int32_t> hash_;
    int32_t tag_ = -1;
};

std::string dump_ir(const Block &b);

} // namespace cafejit
