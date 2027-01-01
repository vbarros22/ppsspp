// Gerador de codigo PowerPC 750 (Espresso). Interno.
//
// Registradores enquanto o codigo gerado roda:
//   r31 contexto do guest       r30 ponteiro para a RAM do guest
//   r29 ram_size - 3            r28 ciclos restantes
//   r27 tabela de saltos indiretos
//   r14-r26 valores que precisam sobreviver a chamadas
//   r7-r12  valores que nao atravessam chamadas
//   r0, r3-r6 temporarios.   f4-f13 e f14-f25: o mesmo para float; f0-f3 temporarios.
//   r2 e r13 pertencem ao sistema: nunca tocamos.
#pragma once
#include "Core/MIPS/PPC/cafejit/ir.h"
#include <vector>

namespace cafejit {

struct EnterState {      // lido e escrito pelo trampolim; a ordem importa
    uint32_t pc, reason;
    int32_t budget;
    uint32_t ram, limit, table;
};

constexpr int kPageBits = 12;

namespace ppc {
constexpr int kSpillSlots = 128;
constexpr int kStateSlot = 8 + kSpillSlots * 4;       // EnterState* na pilha
constexpr int kSaveArea = kStateSlot + 8;             // r14..r31
constexpr int kFrame = (kSaveArea + 18 * 4 + 15) & ~15;

inline uint32_t D(int op, int t, int a, int32_t imm) {
    return uint32_t(op) << 26 | uint32_t(t) << 21 | uint32_t(a) << 16 | (uint32_t(imm) & 0xFFFF);
}
// Forma X/XO: os campos sao (bits 6-10), (11-15), (16-20).
inline uint32_t X(int xo, int f1, int f2, int f3) {
    return 31u << 26 | uint32_t(f1) << 21 | uint32_t(f2) << 16 | uint32_t(f3) << 11 | uint32_t(xo) << 1;
}
inline uint32_t rlw(int op, int dst, int src, int sh, int mb, int me) {
    return uint32_t(op) << 26 | uint32_t(src) << 21 | uint32_t(dst) << 16 | uint32_t(sh) << 11 |
           uint32_t(mb) << 6 | uint32_t(me) << 1;
}
constexpr uint32_t BCTR = 0x4E800420, BCTRL = 0x4E800421, BLR = 0x4E800020;
constexpr uint32_t MFLR0 = 0x7C0802A6, MTLR0 = 0x7C0803A6;
inline uint32_t MTCTR(int r) { return 0x7C0903A6u | uint32_t(r) << 21; }
inline uint32_t B(uint32_t from, uint32_t to) { return 18u << 26 | ((to - from) & 0x03FFFFFC); }
} // namespace ppc

// Quem usa o CafeJIT dentro de outro JIT implementa isto.
class RawEmitter {
public:
    virtual ~RawEmitter() = default;
    // Acrescenta a `out` o codigo de um Raw ou de uma saida. A palavra out[0] fica em
    // `base`. Pode usar r0, r3-r12, ctr, lr e cr0; r14-r26, f14-f25
    // e a pilha sao do CafeJIT.
    virtual void emit_raw(uint32_t id, uint32_t base, std::vector<uint32_t> &out) = 0;
};

struct Target {
    bool little = true;                  // ordem dos bytes da memoria do guest

    // Modo embutido: o hospedeiro emite as saidas, e os enderecos de Load/Store ja' sao
    // indices validos a partir de r30 (sem verificacao). r27, r28 e r29 ficam livres para ele.
    RawEmitter *raw = nullptr;

    // Modo completo, preenchido por Jit.
    uint32_t ram_start = 0;
    uint32_t page_map = 0;               // 0: nao detecta codigo automodificavel
    uint32_t jit = 0, slow_read = 0, slow_write = 0;
    uint32_t exit_zero = 0, exit_reason = 0, indirect = 0;
};

class Codegen {
public:
    // false: o bloco nao coube nos limites. Pode ser reutilizado para o proximo bloco.
    bool run(const Target &t, Block &blk, uint32_t address);
    std::vector<uint32_t> out;
    std::vector<Block::Link> links;
    std::vector<std::pair<int32_t, uint32_t>> tags;   // (tag, primeira palavra)
    uint32_t spills = 0;

private:
    struct Loc { int8_t reg = -1; int16_t slot = -1; };
    struct Cold {
        enum Kind { Load, Store, Exit } kind;
        uint32_t at, back;               // desvio que chega aqui e ponto de retorno
        int dst, addr, val;
        uint8_t size;
        size_t inst;
    };

    void w(uint32_t v) { out.push_back(v); }
    uint32_t here() const { return uint32_t(out.size()); }
    uint32_t pc_of(uint32_t word) const { return addr_ + word * 4; }
    void li(int r, uint32_t v);
    void mr(int d, int s) { if (d != s) w(ppc::X(444, s, d, s)); }
    void call(uint32_t fn);
    void branch_to(uint32_t target) { w(ppc::B(pc_of(here()), target)); }
    uint32_t bc_placeholder(bool when, int bit);
    void bind(uint32_t at);              // desvio curto em `at` passa a vir para ca'
    void compare(Cond cc, int a, int b);
    static void branch_cond(Cond cc, bool *when, int *bit);

    int use(int v, int scratch);
    int def(size_t n);
    void release(size_t n);
    bool is_const(int v) const { return blk_->ir[size_t(v)].op == Op::Const; }
    uint32_t cval(int v) const { return blk_->ir[size_t(v)].imm; }

    void binary(size_t n, const Inst &i);
    void load(size_t n, const Inst &i);
    void store(size_t n, const Inst &i);
    int ram_offset(int addr, int scratch);
    void static_exit(const Inst &i);
    void cold_paths();

    bool clobbers(const Inst &i) const;
    bool fits() const;

    Target t_;
    Block *blk_ = nullptr;
    uint32_t addr_ = 0;
    bool ok_ = true;
    std::vector<Loc> loc_;
    std::vector<int> last_;
    std::vector<char> crosses_;
    std::vector<int> last_call_;
    mutable std::vector<int> ends_;
    std::vector<Cold> cold_;
    int owner_[2][32];                   // inteiros e floats
    std::vector<int16_t> free_slots_;
    int next_slot_ = 0;
};

} // namespace cafejit
