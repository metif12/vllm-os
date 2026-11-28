module infer

import math
import os
import sync

// Phase-1b transformer forward (Qwen3-style decoder, GQA + QK-norm + RoPE).
// Pure V, caller-owned buffers, no allocation inside the token loop:
// ForwardCtx owns arenas (KV caches) and scratch; decode_step reuses them.
// Weights stream from the GGUF blob via fused Q4/Q8 dots (never
// materialized). The v1 1.7B target is Q4_K_M (super-blocks, follow-up);
// this forward runs the Q4_0/Q4_1/F32/i8 types real small models ship.

// q4_0_matvec computes out = W*x for a Q4_0 row-major [rows x cols]
// matrix stored as packed 18-byte blocks (cols must divide 32).
@[direct_array_access]
pub fn q4_0_matvec(data []u8, rows int, cols int, x []f32, mut out []f32) {
	blocks_per_row := cols / 32
	for r in 0 .. rows {
		mut s := f32(0)
		base := r * blocks_per_row
		for b in 0 .. blocks_per_row {
			s += q4_0_dot_row(block_q40_at(data, base + b), x, b * 32)
		}
		out[r] = s
	}
}

// q4_1_matvec computes out = W*x for a Q4_1 row-major matrix (20B blocks).
@[direct_array_access]
pub fn q4_1_matvec(data []u8, rows int, cols int, x []f32, mut out []f32) {
	blocks_per_row := cols / 32
	for r in 0 .. rows {
		mut s := f32(0)
		base := r * blocks_per_row
		for b in 0 .. blocks_per_row {
			s += q4_1_dot_row(block_q41_at(data, base + b), x, b * 32)
		}
		out[r] = s
	}
}

// i8_matvec computes out = W*x for a plain-int8 row-major matrix
// (quantized token embeddings / tied output head).
@[direct_array_access]
pub fn i8_matvec(data []u8, rows int, cols int, x []f32, mut out []f32) {
	for r in 0 .. rows {
		base := r * cols
		mut s := f32(0)
		for c in 0 .. cols {
			s += f32(i8(data[base + c])) * x[c]
		}
		out[r] = s
	}
}

// embed_gather_i8 copies row id of an i8 [vocab x dim] matrix as f32.
@[direct_array_access]
pub fn embed_gather_i8(data []u8, dim int, id int, mut out []f32) {
	base := id * dim
	for d in 0 .. out.len {
		out[d] = f32(i8(data[base + d]))
	}
}

// embed_gather decodes row id of the token embedding matrix as f32,
// dispatching on the stored quant (Unsloth ships Q6_K super-blocks;
// older files may carry plain i8).
@[direct_array_access]
pub fn embed_gather(blob []u8, gguf GgufModel, dim int, id int, mut out []f32) ! {
	info := gguf.find('token_embd.weight') or { return error('gguf: missing token_embd.weight') }
	data := tensor_bytes(blob, gguf, 'token_embd.weight')!
	if info.typ == .q6_k {
		embed_gather_q6_k(data, dim, id, mut out)
	} else if info.typ == .q4_k {
		embed_gather_q4_k(data, dim, id, mut out)
	} else if info.typ == .iq4_nl {
		embed_gather_iq4_nl(data, dim, id, mut out)
	} else if info.typ == .q2_0 {
		embed_gather_q2_0(data, dim, id, mut out)
	} else {
		embed_gather_i8(data, dim, id, mut out)
	}
}

// rope_q_in_place rotates one q-head; the kv-head k slice is rotated once
// per group via rope_in_place with the group's first q head. Split-half
// pairing matches rope_in_place (HF/Qwen3 convention).
@[direct_array_access]
fn rope_q_in_place(mut q []f32, cos_sin []f32, head_dim int) {
	half := head_dim / 2
	for h in 0 .. half {
		c := cos_sin[h]
		s := cos_sin[half + h]
		if h < q.len && half + h < q.len {
			a := q[h]
			b := q[half + h]
			q[h] = a * c - b * s
			q[half + h] = a * s + b * c
		}
	}
}

// ForwardCtx owns everything the token loop touches: config, weight blob
// + table, KV arenas, and reused scratch (no per-token allocation).
pub struct ForwardCtx {
pub mut:
	cfg     Qwen3Config
	gguf    GgufModel
	blob    []u8
	k_cache []KVCache // layers * heads_kv, dim = head_dim
	v_cache []KVCache
	pos     int
	// scratch buffers, sized once at build
	hidden   []f32
	normed   []f32
	q        []f32
	k        []f32
	v        []f32
	attn_out []f32
	proj     []f32
	gate     []f32
	up       []f32
	down     []f32
	probs    []f32
	cos_sin  []f32
	logits   []f32
	// pool is the boot-wide persistent worker pool (nil under freestanding /
	// VLLM_THREADS=1, where decode falls back to serial kernels). Copied from
	// Model at request time so decode_step uses no global state.
	pool &WorkerPool = unsafe { nil }
	// phase 10 opt-in sliding-window attention (0 = exact full attention).
	attn_window int
	attn_sinks  int
}

// new_forward_ctx allocates arenas for ctx_cap tokens of KV per head.
pub fn new_forward_ctx(cfg Qwen3Config, gguf GgufModel, blob []u8) !ForwardCtx {
	return new_forward_ctx_cap(cfg, gguf, blob, cfg.ctx_cap)
}

// new_forward_ctx_cap allocates KV arenas for cap tokens per head,
// clamped to 1..cfg.ctx_cap. The serve path sizes cap to the actual
// request (prompt + max_tokens) instead of the full 4k: full arenas are
// ~900 MB zero-fill per request on the 0.6B shape, which dwarfs decode.
// Short requests stay correct -- pos can never exceed prompt + max_tokens.
pub fn new_forward_ctx_cap(cfg Qwen3Config, gguf GgufModel, blob []u8, cap_ int) !ForwardCtx {
	cap := if cap_ < 1 {
		1
	} else if cap_ > cfg.ctx_cap {
		cfg.ctx_cap
	} else {
		cap_
	}
	h := cfg.hidden
	nh := cfg.heads_q
	nkv := cfg.heads_kv
	hd := cfg.head_dim
	vd := cfg.v_dim
	mut k_cache := []KVCache{cap: cfg.layers * nkv}
	mut v_cache := []KVCache{cap: cfg.layers * nkv}
	for _ in 0 .. cfg.layers * nkv {
		k_cache << new_kv_cache(hd, cap)!
		v_cache << new_kv_cache(vd, cap)!
	}
	inter := cfg.intermediate
	vocab := vocab_size(gguf)
	return ForwardCtx{
		cfg:      cfg
		gguf:     gguf
		blob:     blob
		k_cache:  k_cache
		v_cache:  v_cache
		hidden:   []f32{len: h}
		normed:   []f32{len: h}
		q:        []f32{len: nh * hd}
		k:        []f32{len: nkv * hd}
		v:        []f32{len: nkv * vd}
		attn_out: []f32{len: nh * vd}
		proj:     []f32{len: h}
		gate:     []f32{len: inter}
		up:       []f32{len: inter}
		down:     []f32{len: h}
		probs:    []f32{len: cap}
		cos_sin:  []f32{len: hd}
		logits:   []f32{len: vocab}
	}
}

fn vocab_size(g GgufModel) int {
	for t in g.tensors {
		if t.name == 'token_embd.weight' && t.shape.len == 2 {
			return int(t.shape[1])
		}
	}
	return 151936
}

// layer_tensors borrows one block's weight slices from the blob.
struct LayerTensors {
	q    []u8
	k    []u8
	v    []u8
	o    []u8
	qn   []f32
	kn   []f32
	an   []f32
	gate []u8
	up   []u8
	down []u8
	// down_typ selects the ffn_down kernel: Unsloth mixes Q4_1 (early
	// layers) with Q4_0 (later layers) in one file, so the forward must
	// dispatch per tensor instead of assuming one quant.
	down_typ GgmlType
	fn_      []f32
}

fn (f ForwardCtx) layer_tensors(l int) !LayerTensors {
	p := 'blk.${l}.'
	down_info := f.gguf.find(p + 'ffn_down.weight') or {
		return error('gguf: missing tensor ${p}ffn_down.weight')
	}
	return LayerTensors{
		q:        tensor_bytes(f.blob, f.gguf, p + 'attn_q.weight')!
		k:        tensor_bytes(f.blob, f.gguf, p + 'attn_k.weight')!
		v:        tensor_bytes(f.blob, f.gguf, p + 'attn_v.weight')!
		o:        tensor_bytes(f.blob, f.gguf, p + 'attn_output.weight')!
		qn:       f32_row(tensor_bytes(f.blob, f.gguf, p + 'attn_q_norm.weight')!)
		kn:       f32_row(tensor_bytes(f.blob, f.gguf, p + 'attn_k_norm.weight')!)
		an:       f32_row(tensor_bytes(f.blob, f.gguf, p + 'attn_norm.weight')!)
		gate:     tensor_bytes(f.blob, f.gguf, p + 'ffn_gate.weight')!
		up:       tensor_bytes(f.blob, f.gguf, p + 'ffn_up.weight')!
		down:     tensor_bytes(f.blob, f.gguf, p + 'ffn_down.weight')!
		down_typ: down_info.typ
		fn_:      f32_row(tensor_bytes(f.blob, f.gguf, p + 'ffn_norm.weight')!)
	}
}

// f32_row reinterprets a little-endian f32 blob slice (caller-sized).
pub fn f32_row(data []u8) []f32 {
	n := data.len / 4
	mut out := []f32{len: n}
	for i in 0 .. n {
		bits := u32(data[i * 4]) | (u32(data[i * 4 + 1]) << 8) | (u32(data[i * 4 + 2]) << 16) | (u32(data[i * 4 + 3]) << 24)
		out[i] = *unsafe { &f32(&bits) }
	}
	return out
}

// --- Batched decode for speculative verification -------------------------
//
// BatchCtx owns k-wide scratch. decode_batch runs k tokens through the
// weight-shared batched matmuls (each weight block dequantized once against
// all k activations) and produces k logits rows — one per token position.
// The caller verifies drafts against those logits and rolls the KV cache
// back to the accepted prefix. All buffers are allocated once up front;
// nothing allocates inside the verify loop.

pub struct BatchCtx {
pub:
	k int
mut:
	hidden  []f32
	normed  []f32
	q       []f32
	kk      []f32
	vv      []f32
	attn    []f32
	proj    []f32
	gate    []f32
	up      []f32
	down    []f32
	probs   []f32
	cos_sin []f32
	logits  []f32
}

// new_batch_ctx allocates scratch for max_k simultaneous tokens. It rejects
// weights the batched kernels do not cover, so the caller can fall back to
// the serial verifier for other quant mixes.
pub fn new_batch_ctx(cfg Qwen3Config, gguf GgufModel, max_k int) !BatchCtx {
	if max_k < 1 {
		return error('batch: max_k must be >= 1')
	}
	// Only the v1 Q4_0/Q4_1/Q6_K mix has batched kernels.
	for l in 0 .. cfg.layers {
		p := 'blk.${l}.'
		for suffix in ['attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight',
			'ffn_gate.weight', 'ffn_up.weight'] {
			info := gguf.find(p + suffix) or { return error('batch: missing ${p}${suffix}') }
			if info.typ != .q4_0 {
				return error('batch: unsupported quant ${info.typ} on ${suffix}')
			}
		}
	}
	emb_info := gguf.find('token_embd.weight') or {
		return error('batch: missing token_embd.weight')
	}
	if emb_info.typ != .q6_k {
		return error('batch: unsupported head quant ${emb_info.typ}')
	}
	vocab := vocab_size(gguf)
	h := cfg.hidden
	nh := cfg.heads_q
	nkv := cfg.heads_kv
	hd := cfg.head_dim
	vd := cfg.v_dim
	inter := cfg.intermediate
	return BatchCtx{
		k:       max_k
		hidden:  []f32{len: max_k * h}
		normed:  []f32{len: max_k * h}
		q:       []f32{len: max_k * nh * hd}
		kk:      []f32{len: max_k * nkv * hd}
		vv:      []f32{len: max_k * nkv * vd}
		attn:    []f32{len: max_k * nh * vd}
		proj:    []f32{len: max_k * h}
		gate:    []f32{len: max_k * inter}
		up:      []f32{len: max_k * inter}
		down:    []f32{len: max_k * h}
		probs:   []f32{len: max_k * cfg.ctx_cap}
		cos_sin: []f32{len: max_k * hd}
		logits:  []f32{len: max_k * vocab}
	}
}

// decode_batch runs tokens[0..k) at positions f.pos..f.pos+k-1 and leaves
// f.logits at the distribution after the last token. The per-token logits
// are in batch.logits rows [t][vocab]. KV caches gain k rows; callers that
// reject a draft must truncate them via KVCache.truncate_to.
pub fn (mut f ForwardCtx) decode_batch(mut b &BatchCtx, tokens []int) ! {
	k := tokens.len
	if k < 1 || k > b.k {
		return error('batch: k=${k} outside 1..${b.k}')
	}
	h := f.cfg.hidden
	nh := f.cfg.heads_q
	nkv := f.cfg.heads_kv
	hd := f.cfg.head_dim
	vd := f.cfg.v_dim
	inter := f.cfg.intermediate
	q_rows := nh * hd
	k_rows := nkv * hd
	v_rows := nkv * vd
	scale := f32(1.0 / math.sqrt(f64(hd)))
	start_pos := f.pos
	for t in 0 .. k {
		embed_gather(f.blob, f.gguf, h, tokens[t], mut b.hidden[t * h..(t + 1) * h])!
		rope_table(mut b.cos_sin[t * hd..(t + 1) * hd], start_pos + t, hd, f.cfg.rope_theta)
	}
	for l in 0 .. f.cfg.layers {
		lt := f.layer_tensors(l)!
		// attention block: norm -> batched q/k/v -> norm/RoPE -> KV append
		// -> causal attention -> batched o-proj -> residual.
		for t in 0 .. k {
			for i in 0 .. h {
				b.normed[t * h + i] = b.hidden[t * h + i]
			}
			rmsnorm_in_place(mut b.normed[t * h..(t + 1) * h], lt.an, f.cfg.rms_norm_eps)
		}
		q4_0_matmul_c(lt.q, b.normed, mut b.q, k, q_rows, h)
		q4_0_matmul_c(lt.k, b.normed, mut b.kk, k, k_rows, h)
		q4_0_matmul_c(lt.v, b.normed, mut b.vv, k, v_rows, h)
		gqa := nh / nkv
		for t in 0 .. k {
			for qh in 0 .. nh {
				rmsnorm_in_place(mut b.q[t * q_rows + qh * hd..t * q_rows + (qh + 1) * hd], lt.qn,
					f.cfg.rms_norm_eps)
			}
			for kh in 0 .. nkv {
				rmsnorm_in_place(mut b.kk[t * k_rows + kh * hd..t * k_rows + (kh + 1) * hd], lt.kn,
					f.cfg.rms_norm_eps)
			}
			for kh in 0 .. nkv {
				rope_in_place(mut b.q[t * q_rows + kh * gqa * hd..t * q_rows + (kh * gqa + 1) * hd], mut b.kk[t * k_rows + kh * hd..t * k_rows + (kh + 1) * hd],
					b.cos_sin[t * hd..(t + 1) * hd], hd)
				for g in 1 .. gqa {
					rope_q_in_place(mut b.q[t * q_rows + (kh * gqa + g) * hd..t * q_rows +
						(kh * gqa + g + 1) * hd], b.cos_sin[t * hd..(t + 1) * hd], hd)
				}
			}
			for kh in 0 .. nkv {
				f.k_cache[l * nkv + kh].append(b.kk[t * k_rows + kh * hd..t * k_rows + (kh + 1) * hd])!
				f.v_cache[l * nkv + kh].append(b.vv[t * v_rows + kh * vd..t * v_rows + (kh + 1) * vd])!
			}
		}
		for t in 0 .. k {
			n := start_pos + t + 1
			for qh in 0 .. nh {
				kh := qh / gqa
				attention_prefix(b.q[t * q_rows + qh * hd..t * q_rows + (qh + 1) * hd], &f.k_cache[l * nkv + kh], &f.v_cache[l * nkv + kh], scale, n, mut
					b.probs[t * f.cfg.ctx_cap..], mut b.attn[t * nh * vd + qh * vd..t * nh * vd +
						(qh + 1) * vd])!
			}
		}
		q4_0_matmul_c(lt.o, b.attn, mut b.proj, k, h, nh * vd)
		for t in 0 .. k {
			for i in 0 .. h {
				b.hidden[t * h + i] += b.proj[t * h + i]
			}
		}
		// ffn block: norm -> batched gate/up -> SwiGLU -> batched down -> residual.
		for t in 0 .. k {
			for i in 0 .. h {
				b.normed[t * h + i] = b.hidden[t * h + i]
			}
			rmsnorm_in_place(mut b.normed[t * h..(t + 1) * h], lt.fn_, f.cfg.rms_norm_eps)
		}
		q4_0_matmul_c(lt.gate, b.normed, mut b.gate, k, inter, h)
		q4_0_matmul_c(lt.up, b.normed, mut b.up, k, inter, h)
		for t in 0 .. k {
			silu_in_place(mut b.gate[t * inter..(t + 1) * inter])
			for i in 0 .. inter {
				b.up[t * inter + i] *= b.gate[t * inter + i]
			}
		}
		if lt.down_typ == .q4_1 {
			q4_1_matmul_c(lt.down, b.up, mut b.down, k, h, inter)
		} else {
			q4_0_matmul_c(lt.down, b.up, mut b.down, k, h, inter)
		}
		for t in 0 .. k {
			for i in 0 .. h {
				b.hidden[t * h + i] += b.down[t * h + i]
			}
		}
	}
	// vocab head: final norm per token, then batched Q6_K projection.
	onorm := f32_row(tensor_bytes(f.blob, f.gguf, 'output_norm.weight')!)
	for t in 0 .. k {
		for i in 0 .. h {
			b.normed[t * h + i] = b.hidden[t * h + i]
		}
		rmsnorm_in_place(mut b.normed[t * h..(t + 1) * h], onorm, f.cfg.rms_norm_eps)
	}
	emb := tensor_bytes(f.blob, f.gguf, 'token_embd.weight')!
	// rows is the fixed vocabulary (b.logits is sized for b.k, not k).
	q6_k_matmul_c(emb, b.normed, mut b.logits, k, b.logits.len / b.k, h)
	for i in 0 .. f.logits.len {
		f.logits[i] = b.logits[(k - 1) * f.logits.len + i]
	}
	f.pos += k
}

// compute_logits runs the final norm + tied output head for the token whose
// embedding is already in f.hidden, leaving logits over the vocab. Shared by
// decode_step and batched prefill so both paths use one head implementation.
@[direct_array_access]
fn (mut f ForwardCtx) compute_logits() ! {
	h := f.cfg.hidden
	onorm := f32_row(tensor_bytes(f.blob, f.gguf, 'output_norm.weight')!)
	for i in 0 .. h {
		f.normed[i] = f.hidden[i]
	}
	rmsnorm_in_place(mut f.normed, onorm, f.cfg.rms_norm_eps)
	emb_info := f.gguf.find('token_embd.weight') or {
		return error('gguf: missing token_embd.weight')
	}
	emb := tensor_bytes(f.blob, f.gguf, 'token_embd.weight')!
	if emb_info.typ == .q6_k {
		q6_k_matvec_parallel_pool(f.pool, emb, f.logits.len, h, f.normed, mut f.logits)
	} else if emb_info.typ == .q4_k {
		q4_k_matvec_parallel_pool(f.pool, emb, f.logits.len, h, f.normed, mut f.logits)
	} else if emb_info.typ == .iq4_nl {
		iq4_nl_matvec_parallel_pool(f.pool, emb, f.logits.len, h, f.normed, mut f.logits)
	} else if emb_info.typ == .q2_0 {
		q2_0_matvec_parallel_pool(f.pool, emb, f.logits.len, h, f.normed, mut f.logits)
	} else {
		i8_matvec(emb, f.logits.len, h, f.normed, mut f.logits)
	}
}

// decode_step runs one full forward for the token already in hidden,
// appends kv at pos, and leaves logits over the vocab. No allocation:
// all temporaries are ForwardCtx scratch.
pub fn (mut f ForwardCtx) decode_step() ! {
	h := f.cfg.hidden
	nh := f.cfg.heads_q
	nkv := f.cfg.heads_kv
	hd := f.cfg.head_dim
	vd := f.cfg.v_dim
	inter := f.cfg.intermediate
	scale := f32(1.0 / math.sqrt(f64(hd)))
	rope_table(mut f.cos_sin, f.pos, hd, f.cfg.rope_theta)
	for l in 0 .. f.cfg.layers {
		lt := f.layer_tensors(l)!
		// --- attention block (Pre-Norm: norm into scratch, residual adds
		// back the untouched hidden; never norm hidden in place) ---
		for i in 0 .. h {
			f.normed[i] = f.hidden[i]
		}
		rmsnorm_in_place(mut f.normed, lt.an, f.cfg.rms_norm_eps)
		// q/k/v fork-join: three independent projections over the same
		// normed hidden (serial under freestanding / VLLM_THREADS=1).
		q4_0_matvec_3way_pool(f.pool, lt.q, lt.k, lt.v, nh * hd, nkv * hd, nkv * vd, h, f.normed, mut
			f.q, mut f.k, mut f.v)
		// QK-norm per head (slices passed directly as mut args borrow;
		// never `mut qs := ...` — that implicitly clones and drops the write).
		for qh in 0 .. nh {
			rmsnorm_in_place(mut f.q[qh * hd..(qh + 1) * hd], lt.qn, f.cfg.rms_norm_eps)
		}
		for kh in 0 .. nkv {
			rmsnorm_in_place(mut f.k[kh * hd..(kh + 1) * hd], lt.kn, f.cfg.rms_norm_eps)
		}
		// RoPE: k rotated once per kv head (with first q head), rest q-only.
		gqa := nh / nkv
		for kh in 0 .. nkv {
			rope_in_place(mut f.q[kh * gqa * hd..(kh * gqa + 1) * hd], mut
				f.k[kh * hd..(kh + 1) * hd], f.cos_sin, hd)
			for g in 1 .. gqa {
				rope_q_in_place(mut f.q[(kh * gqa + g) * hd..(kh * gqa + g + 1) * hd], f.cos_sin,
					hd)
			}
		}
		// append kv rows, attend per q head
		for kh in 0 .. nkv {
			f.k_cache[l * nkv + kh].append(f.k[kh * hd..(kh + 1) * hd])!
			f.v_cache[l * nkv + kh].append(f.v[kh * vd..(kh + 1) * vd])!
		}
		for qh in 0 .. nh {
			kh := qh / gqa
			if f.attn_window > 0 {
				attention_step_window(f.q[qh * hd..(qh + 1) * hd], &f.k_cache[l * nkv + kh], &f.v_cache[l * nkv + kh], scale, f.attn_window, f.attn_sinks, mut f.probs, mut f.attn_out[qh * vd..(qh + 1) * vd])!
			} else {
				attention_step(f.q[qh * hd..(qh + 1) * hd], &f.k_cache[l * nkv + kh], &f.v_cache[l * nkv + kh], scale, mut f.probs, mut f.attn_out[qh * vd..(qh + 1) * vd])!
			}
		}
		q4_0_matvec_c(lt.o, h, nh * vd, f.attn_out, mut f.proj)
		for i in 0 .. h {
			f.hidden[i] += f.proj[i]
		}
		// --- FFN block (SwiGLU, same Pre-Norm scratch pattern) ---
		for i in 0 .. h {
			f.normed[i] = f.hidden[i]
		}
		rmsnorm_in_place(mut f.normed, lt.fn_, f.cfg.rms_norm_eps)
		// gate/up fork-join: two independent projections over the same
		// normed hidden (same serial fallback as the q/k/v join above).
		q4_0_matvec_2way_pool(f.pool, lt.gate, lt.up, inter, inter, h, f.normed, mut f.gate, mut
			f.up)
		silu_in_place(mut f.gate)
		for i in 0 .. inter {
			f.up[i] *= f.gate[i]
		}
		if lt.down_typ == .q4_1 {
			q4_1_matvec_c(lt.down, h, inter, f.up, mut f.down)
		} else {
			q4_0_matvec_c(lt.down, h, inter, f.up, mut f.down)
		}
		for i in 0 .. h {
			f.hidden[i] += f.down[i]
		}
	}
	// vocab head (tied embeddings): final norm into scratch, then project.
	f.compute_logits()!
	f.pos++
}

const prefill_block_size = 8

// prefill_batch_supported reports whether every weight consumed by the
// batched layer loop is Q4_0 (Q4_1 only for ffn_down). Other quant types
// keep the serial decode_step path; no batched kernel is guessed from a
// tensor name.
fn prefill_batch_supported(f &ForwardCtx) bool {
	for l in 0 .. f.cfg.layers {
		p := 'blk.${l}.'
		for suffix in ['attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_o.weight',
			'ffn_gate.weight', 'ffn_up.weight'] {
			info := f.gguf.find(p + suffix) or { return false }
			if info.typ != .q4_0 {
				return false
			}
		}
		down := f.gguf.find(p + 'ffn_down.weight') or { return false }
		if down.typ != .q4_0 && down.typ != .q4_1 {
			return false
		}
	}
	return true
}

// prefill feeds the prompt tokens, leaving f.logits at the next position.
// With VLLM_PREFILL_BATCH=1 and an all-Q4_0/Q4_1 layer stack it processes
// blocks of 8 tokens through the shared-weight batched matvec kernels;
// otherwise it uses one decode_step per token. Attention and RoPE stay
// sequential (causal positions are unchanged); only the weight-bound
// projections are shared across the block.
pub fn (mut f ForwardCtx) prefill(ids []int, blob []u8) ! {
	batch := os.getenv('VLLM_PREFILL_BATCH') == '1' && prefill_batch_supported(f) && ids.len > 1
	if !batch {
		for id in ids {
			embed_gather(blob, f.gguf, f.cfg.hidden, id, mut f.hidden)!
			f.decode_step()!
		}
		return
	}
	for start := 0; start < ids.len; start += prefill_block_size {
		mut end := start + prefill_block_size
		if end > ids.len {
			end = ids.len
		}
		f.prefill_block(ids[start..end], blob)!
	}
}

// prefill_block runs one batched block. Buffers are allocated per block
// (prefill happens once per request, not in the decode hot loop).
@[direct_array_access]
fn (mut f ForwardCtx) prefill_block(ids []int, blob []u8) ! {
	k := ids.len
	h := f.cfg.hidden
	nh := f.cfg.heads_q
	nkv := f.cfg.heads_kv
	hd := f.cfg.head_dim
	vd := f.cfg.v_dim
	inter := f.cfg.intermediate
	scale := f32(1.0 / math.sqrt(f64(hd)))
	rows_q := nh * hd
	rows_k := nkv * hd
	rows_v := nkv * vd
	mut hidden_b := []f32{len: k * h}
	mut normed_b := []f32{len: k * h}
	mut q_b := []f32{len: k * rows_q}
	mut k_b := []f32{len: k * rows_k}
	mut v_b := []f32{len: k * rows_v}
	mut attn_b := []f32{len: k * rows_v}
	mut proj_b := []f32{len: k * h}
	mut gate_b := []f32{len: k * inter}
	mut up_b := []f32{len: k * inter}
	mut down_b := []f32{len: k * h}
	for t, id in ids {
		embed_gather(blob, f.gguf, h, id, mut hidden_b[t * h..(t + 1) * h])!
	}
	for l in 0 .. f.cfg.layers {
		lt := f.layer_tensors(l)!
		for t in 0 .. k {
			hn := t * h
			for i in 0 .. h {
				f.normed[i] = hidden_b[hn + i]
			}
			rmsnorm_in_place(mut f.normed, lt.an, f.cfg.rms_norm_eps)
			for i in 0 .. h {
				normed_b[hn + i] = f.normed[i]
			}
		}
		if f.pool != unsafe { nil } {
			mut wg := sync.WaitGroup{}
			wg.add(3)
			spawn fn [lt, normed_b, mut q_b, k, rows_q, h, mut wg] () {
				q4_0_matmul_c(lt.q, normed_b, mut q_b, k, rows_q, h)
				wg.done()
			}()
			spawn fn [lt, normed_b, mut k_b, k, rows_k, h, mut wg] () {
				q4_0_matmul_c(lt.k, normed_b, mut k_b, k, rows_k, h)
				wg.done()
			}()
			spawn fn [lt, normed_b, mut v_b, k, rows_v, h, mut wg] () {
				q4_0_matmul_c(lt.v, normed_b, mut v_b, k, rows_v, h)
				wg.done()
			}()
			wg.wait()
		} else {
			q4_0_matmul_c(lt.q, normed_b, mut q_b, k, rows_q, h)
			q4_0_matmul_c(lt.k, normed_b, mut k_b, k, rows_k, h)
			q4_0_matmul_c(lt.v, normed_b, mut v_b, k, rows_v, h)
		}
		gqa := nh / nkv
		for t in 0 .. k {
			for qh in 0 .. nh {
				rmsnorm_in_place(mut q_b[t * rows_q + qh * hd..t * rows_q + (qh + 1) * hd], lt.qn,
					f.cfg.rms_norm_eps)
			}
			for kh in 0 .. nkv {
				rmsnorm_in_place(mut k_b[t * rows_k + kh * hd..t * rows_k + (kh + 1) * hd], lt.kn,
					f.cfg.rms_norm_eps)
			}
			rope_table(mut f.cos_sin, f.pos + t, hd, f.cfg.rope_theta)
			for kh in 0 .. nkv {
				rope_in_place(mut q_b[t * rows_q + kh * gqa * hd..t * rows_q + (kh * gqa + 1) * hd],
					mut k_b[t * rows_k + kh * hd..t * rows_k + (kh + 1) * hd], f.cos_sin, hd)
				for g in 1 .. gqa {
					rope_q_in_place(mut q_b[t * rows_q + (kh * gqa + g) * hd..t * rows_q + (kh * gqa + g + 1) * hd],
						f.cos_sin, hd)
				}
				f.k_cache[l * nkv + kh].append(k_b[t * rows_k + kh * hd..t * rows_k + (kh + 1) * hd])!
				f.v_cache[l * nkv + kh].append(v_b[t * rows_v + kh * vd..t * rows_v + (kh + 1) * vd])!
			}
			for qh in 0 .. nh {
				kh := qh / gqa
				if f.attn_window > 0 {
					attention_step_window(q_b[t * rows_q + qh * hd..t * rows_q + (qh + 1) * hd], &f.k_cache[l * nkv + kh], &f.v_cache[l * nkv + kh], scale, f.attn_window, f.attn_sinks, mut
						f.probs, mut attn_b[t * rows_v + qh * vd..t * rows_v + (qh + 1) * vd])!
				} else {
					attention_step(q_b[t * rows_q + qh * hd..t * rows_q + (qh + 1) * hd], &f.k_cache[l * nkv + kh], &f.v_cache[l * nkv + kh], scale, mut f.probs, mut attn_b[t * rows_v + qh * vd..t * rows_v + (qh + 1) * vd])!
				}
			}
		}
		q4_0_matmul_c(lt.o, attn_b, mut proj_b, k, h, rows_v)
		for t in 0 .. k {
			hn := t * h
			for i in 0 .. h {
				hidden_b[hn + i] += proj_b[hn + i]
				f.normed[i] = hidden_b[hn + i]
			}
			rmsnorm_in_place(mut f.normed, lt.fn_, f.cfg.rms_norm_eps)
			for i in 0 .. h {
				normed_b[hn + i] = f.normed[i]
			}
		}
		if f.pool != unsafe { nil } {
			mut wg := sync.WaitGroup{}
			wg.add(2)
			spawn fn [lt, normed_b, mut gate_b, k, inter, h, mut wg] () {
				q4_0_matmul_c(lt.gate, normed_b, mut gate_b, k, inter, h)
				wg.done()
			}()
			spawn fn [lt, normed_b, mut up_b, k, inter, h, mut wg] () {
				q4_0_matmul_c(lt.up, normed_b, mut up_b, k, inter, h)
				wg.done()
			}()
			wg.wait()
		} else {
			q4_0_matmul_c(lt.gate, normed_b, mut gate_b, k, inter, h)
			q4_0_matmul_c(lt.up, normed_b, mut up_b, k, inter, h)
		}
		for t in 0 .. k {
			off := t * inter
			silu_in_place(mut gate_b[off..off + inter])
			for i in 0 .. inter {
				up_b[off + i] *= gate_b[off + i]
			}
		}
		if lt.down_typ == .q4_1 {
			q4_1_matmul_c(lt.down, up_b, mut down_b, k, h, inter)
		} else {
			q4_0_matmul_c(lt.down, up_b, mut down_b, k, h, inter)
		}
		for t in 0 .. k {
			hn := t * h
			for i in 0 .. h {
				hidden_b[hn + i] += down_b[hn + i]
			}
		}
	}
	last := (k - 1) * h
	for i in 0 .. h {
		f.hidden[i] = hidden_b[last + i]
	}
	f.compute_logits()!
	f.pos += k
}
