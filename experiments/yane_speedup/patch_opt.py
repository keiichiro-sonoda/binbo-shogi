"""binbo: speed patches for YaneuraOu (GPL-3.0). usage: patch_opt.py <source dir> A|B|AB|ABC|ABCD|ABCDE
A: when the previous state's accumulator is not computed, build it from the nearest computed ancestor
   (up to 4 moves back) by applying each move's diff, per perspective; a perspective whose own king moved
   on the way is rebuilt from scratch (only that side). Integer adds/subs mod 2^16: same result as refresh.
B: update_accumulator reads the previous accumulator by reference instead of copying it (2 KB) by value.
C (needs A): in A, a perspective whose king moved is built from a per-thread cache keyed by (perspective, king square):
   the cached accumulator plus the piece list it was built from; only pieces whose BonaPiece differs are
   subtracted/added. Cache entries are valid only for the same FeatureTransformer and parameter-load count.
D: AffineTransformSparseInput (AVX2 path): four independent accumulators over the non-zero input blocks instead of one
   dependency chain, summed at the end. dpbusd (VNNI) and maddubs+madd+add (AVX2) add into int32 lanes with wrapping
   adds (any int16 saturation happens inside one block, before the accumulator), so the sum is bit-identical.
E (needs A, B, C): accumulator updates (update_accumulator, A's diff path, C's cache) are applied in one pass over
   register tiles (copy + all subtractions + all additions per tile) instead of a copy and one pass per feature.
   int16 adds/subs wrap mod 2^16, so the order does not matter: bit-identical."""
import sys
from pathlib import Path
S = Path(sys.argv[1]); which = sys.argv[2]
f = S / "eval/nnue/nnue_feature_transformer.h"
s = f.read_text(encoding="utf-8")
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
if "B" in which:
    rep("		const auto prev_accumulator = pos.state()->previous->accumulator;\n",
        "		const auto& prev_accumulator = pos.state()->previous->accumulator;  // binbo: reference, not a 2 KB copy\n")
if "A" in which:
    rep("#include <cstring>  // std::memset()\n", "#include <cstring>  // std::memset()\n#include <type_traits>\n")
    rep("		if (refresh || !UpdateAccumulatorIfPossible(pos)) {\n			refresh_accumulator(pos);\n		}\n",
        "		if (refresh || (!UpdateAccumulatorIfPossible(pos) && !update_from_ancestor(pos))) {\n			refresh_accumulator(pos);\n		}\n")
    rep("	// Calculate cumulative value using difference calculation\n",
r'''	// binbo: build the accumulator from the nearest computed ancestor (at most kMaxBack moves back).
	// Returns false (caller does a full refresh) when there is none, or a null move / root is on the way.
	bool update_from_ancestor(const Position& pos) const {
		static_assert(kRefreshTriggers.size() == 1);
		// binbo: the index rule below is HalfKP<kFriend>'s (no mirroring); other feature sets must not take this path (review 1, middle)
		static_assert(std::is_same_v<RawFeatures, Features::FeatureSet<Features::HalfKP<Features::Side::kFriend>>>,
		              "update_from_ancestor / refresh_from_cache assume HalfKP<kFriend>");
		constexpr int kMaxBack = 4;
		StateInfo* now = pos.state();
		const StateInfo* chain[kMaxBack];
		int n = 0;
		const StateInfo* s = now;
		for (;;) {
			if (n == kMaxBack || s->pliesFromNull == 0) return false;  // too far, or null move / root
			chain[n++] = s;
			const StateInfo* prev = s->previous;
			if (!prev) return false;
			if (prev->accumulator.computed_accumulation) break;
			s = prev;
		}
		const auto& anc = chain[n - 1]->previous->accumulator;
		auto& accumulator = now->accumulator;
		bool need_refresh[2] = {false, false};
		for (int k = 0; k < n; ++k) {
			const auto& dp = chain[k]->dirtyPiece;
			for (int i = 0; i < dp.dirty_num; ++i)
				if (dp.pieceNo[i] >= PIECE_NUMBER_KING) need_refresh[dp.pieceNo[i] - PIECE_NUMBER_KING] = true;
		}
		Features::IndexList active_indices[2];
		if (need_refresh[BLACK] || need_refresh[WHITE])
			RawFeatures::AppendActiveIndices(pos, kRefreshTriggers[0], active_indices);
		for (Color perspective : {BLACK, WHITE}) {
#if defined(VECTOR)
			constexpr IndexType kNumChunks = kHalfDimensions / (sizeof(vec_t) / sizeof(BiasType));
			auto accumulation = reinterpret_cast<vec_t*>(&accumulator.accumulation[perspective][0][0]);
			auto add = [&](IndexType index) {
				auto column = reinterpret_cast<const vec_t*>(&weights_[kHalfDimensions * index]);
				for (IndexType j = 0; j < kNumChunks; ++j) accumulation[j] = vec_add_16(accumulation[j], column[j]);
			};
			auto sub = [&](IndexType index) {
				auto column = reinterpret_cast<const vec_t*>(&weights_[kHalfDimensions * index]);
				for (IndexType j = 0; j < kNumChunks; ++j) accumulation[j] = vec_sub_16(accumulation[j], column[j]);
			};
#else
			auto add = [&](IndexType index) {
				for (IndexType j = 0; j < kHalfDimensions; ++j) accumulator.accumulation[perspective][0][j] += weights_[kHalfDimensions * index + j];
			};
			auto sub = [&](IndexType index) {
				for (IndexType j = 0; j < kHalfDimensions; ++j) accumulator.accumulation[perspective][0][j] -= weights_[kHalfDimensions * index + j];
			};
#endif
			if (need_refresh[perspective]) {
				std::memcpy(accumulator.accumulation[perspective][0], biases_, kHalfDimensions * sizeof(BiasType));
				for (const auto index : active_indices[perspective]) add(index);
				continue;
			}
			std::memcpy(accumulator.accumulation[perspective][0], anc.accumulation[perspective][0], kHalfDimensions * sizeof(BiasType));
			// same index rule as HalfKP<kFriend>::AppendChangedIndices with the current king square (it did not move)
			const BonaPiece* pieces = (perspective == BLACK) ? pos.eval_list()->piece_list_fb() : pos.eval_list()->piece_list_fw();
			const Square sq_k = static_cast<Square>((pieces[PIECE_NUMBER_KING + perspective] - f_king) % SQ_NB);
			for (int k = n - 1; k >= 0; --k) {
				const auto& dp = chain[k]->dirtyPiece;
				for (int i = 0; i < dp.dirty_num; ++i) {
					if (dp.pieceNo[i] >= PIECE_NUMBER_KING) continue;
					sub(static_cast<IndexType>(fe_end) * static_cast<IndexType>(sq_k) + static_cast<BonaPiece>(dp.changed_piece[i].old_piece.from[perspective]));
					add(static_cast<IndexType>(fe_end) * static_cast<IndexType>(sq_k) + static_cast<BonaPiece>(dp.changed_piece[i].new_piece.from[perspective]));
				}
			}
		}
		accumulator.computed_accumulation = true;
		accumulator.computed_score = false;
		return true;
	}

	// Calculate cumulative value using difference calculation
''')
if "C" in which:
    assert "A" in which
    rep("#include <type_traits>\n", "#include <type_traits>\n#include <atomic>\n#include <memory>\n")
    rep("class FeatureTransformer {\n", "// binbo: counts parameter loads in this process (invalidates the per-thread refresh cache)\ninline std::atomic<std::uint32_t> binbo_param_loads{0};\n\nclass FeatureTransformer {\n")
    rep("	Tools::Result ReadParameters(std::istream& stream) {\n", "	Tools::Result ReadParameters(std::istream& stream) {\n		binbo_param_loads.fetch_add(1);\n")
    rep(r"""			if (need_refresh[perspective]) {
				std::memcpy(accumulator.accumulation[perspective][0], biases_, kHalfDimensions * sizeof(BiasType));
				for (const auto index : active_indices[perspective]) add(index);
				continue;
			}
""", r"""			if (need_refresh[perspective]) {
				refresh_from_cache(pos, perspective, accumulator.accumulation[perspective][0]);
				continue;
			}
""")
    rep("		Features::IndexList active_indices[2];\n		if (need_refresh[BLACK] || need_refresh[WHITE])\n			RawFeatures::AppendActiveIndices(pos, kRefreshTriggers[0], active_indices);\n", "")
    rep("	// Calculate cumulative value using difference calculation\n", r"""	// binbo: per-thread cache of (perspective, king square) -> accumulator and the piece list it was built from.
	struct alignas(kCacheLineSize) RefreshEntry {
		BiasType acc[kHalfDimensions];
		BonaPiece pieces[PIECE_NUMBER_KING];
		const FeatureTransformer* owner;
		std::uint32_t loads;
	};
	void refresh_from_cache(const Position& pos, Color perspective, BiasType* out) const {
		thread_local std::unique_ptr<RefreshEntry[]> table;
		if (!table) {
			table.reset(new RefreshEntry[int(COLOR_NB) * int(SQ_NB)]);
			for (int k = 0; k < int(COLOR_NB) * int(SQ_NB); ++k) table[k].owner = nullptr;
		}
		const BonaPiece* pieces = (perspective == BLACK) ? pos.eval_list()->piece_list_fb() : pos.eval_list()->piece_list_fw();
		const Square sq_k = static_cast<Square>((pieces[PIECE_NUMBER_KING + perspective] - f_king) % SQ_NB);
		RefreshEntry& e = table[int(perspective) * int(SQ_NB) + int(sq_k)];
		const std::uint32_t loads = binbo_param_loads.load(std::memory_order_relaxed);
		const IndexType base = static_cast<IndexType>(fe_end) * static_cast<IndexType>(sq_k);
#if defined(VECTOR)
		constexpr IndexType kNumChunks = kHalfDimensions / (sizeof(vec_t) / sizeof(BiasType));
		auto acc = reinterpret_cast<vec_t*>(e.acc);
		auto add = [&](IndexType index) {
			auto column = reinterpret_cast<const vec_t*>(&weights_[kHalfDimensions * index]);
			for (IndexType j = 0; j < kNumChunks; ++j) acc[j] = vec_add_16(acc[j], column[j]);
		};
		auto sub = [&](IndexType index) {
			auto column = reinterpret_cast<const vec_t*>(&weights_[kHalfDimensions * index]);
			for (IndexType j = 0; j < kNumChunks; ++j) acc[j] = vec_sub_16(acc[j], column[j]);
		};
#else
		auto add = [&](IndexType index) { for (IndexType j = 0; j < kHalfDimensions; ++j) e.acc[j] += weights_[kHalfDimensions * index + j]; };
		auto sub = [&](IndexType index) { for (IndexType j = 0; j < kHalfDimensions; ++j) e.acc[j] -= weights_[kHalfDimensions * index + j]; };
#endif
		if (e.owner != this || e.loads != loads) {
			std::memcpy(e.acc, biases_, kHalfDimensions * sizeof(BiasType));
			for (int i = 0; i < PIECE_NUMBER_KING; ++i) add(base + pieces[i]);
			std::memcpy(e.pieces, pieces, sizeof(e.pieces));
			e.owner = this;
			e.loads = loads;
		} else {
			for (int i = 0; i < PIECE_NUMBER_KING; ++i)
				if (e.pieces[i] != pieces[i]) {
					sub(base + e.pieces[i]);
					add(base + pieces[i]);
					e.pieces[i] = pieces[i];
				}
		}
		std::memcpy(out, e.acc, kHalfDimensions * sizeof(BiasType));
	}

	// Calculate cumulative value using difference calculation
""")
f.write_text(s, encoding="utf-8")

if "E" in which:
    assert "A" in which and "B" in which and "C" in which
    t = f.read_text(encoding="utf-8")
    def rp(old, new):
        global t
        assert t.count(old) == 1, old[:70]
        t = t.replace(old, new)
    # helper
    rp("	// binbo: per-thread cache of (perspective, king square) -> accumulator and the piece list it was built from.\n",
"""	// binbo: dst = src - sum(w[subs]) + sum(w[adds]) in one pass over register tiles (int16, wraps: order-free).
	// dst may equal src.
	void apply_changes(BiasType* dst, const BiasType* src, const IndexType* subs, int ns, const IndexType* adds, int na) const {
#if defined(VECTOR)
		constexpr IndexType kNumChunks = kHalfDimensions / (sizeof(vec_t) / sizeof(BiasType));
		// tile of 8 registers, or the largest of 4/2/1 that divides the width (review of D/E, middle)
		constexpr IndexType kTile = kNumChunks % 8 == 0 ? 8 : kNumChunks % 4 == 0 ? 4 : kNumChunks % 2 == 0 ? 2 : 1;
		auto d = reinterpret_cast<vec_t*>(dst);
		auto s = reinterpret_cast<const vec_t*>(src);
		for (IndexType t0 = 0; t0 < kNumChunks; t0 += kTile) {
			vec_t r[kTile];
			for (IndexType j = 0; j < kTile; ++j) r[j] = s[t0 + j];
			for (int k = 0; k < ns; ++k) {
				auto column = reinterpret_cast<const vec_t*>(&weights_[kHalfDimensions * subs[k]]) + t0;
				for (IndexType j = 0; j < kTile; ++j) r[j] = vec_sub_16(r[j], column[j]);
			}
			for (int k = 0; k < na; ++k) {
				auto column = reinterpret_cast<const vec_t*>(&weights_[kHalfDimensions * adds[k]]) + t0;
				for (IndexType j = 0; j < kTile; ++j) r[j] = vec_add_16(r[j], column[j]);
			}
			for (IndexType j = 0; j < kTile; ++j) d[t0 + j] = r[j];
		}
#else
		if (dst != src) std::memcpy(dst, src, kHalfDimensions * sizeof(BiasType));
		for (int k = 0; k < ns; ++k) for (IndexType j = 0; j < kHalfDimensions; ++j) dst[j] -= weights_[kHalfDimensions * subs[k] + j];
		for (int k = 0; k < na; ++k) for (IndexType j = 0; j < kHalfDimensions; ++j) dst[j] += weights_[kHalfDimensions * adds[k] + j];
#endif
	}

	// binbo: per-thread cache of (perspective, king square) -> accumulator and the piece list it was built from.
""")
    # A's diff path
    rp("""			std::memcpy(accumulator.accumulation[perspective][0], anc.accumulation[perspective][0], kHalfDimensions * sizeof(BiasType));
			// same index rule as HalfKP<kFriend>::AppendChangedIndices with the current king square (it did not move)
			const BonaPiece* pieces = (perspective == BLACK) ? pos.eval_list()->piece_list_fb() : pos.eval_list()->piece_list_fw();
			const Square sq_k = static_cast<Square>((pieces[PIECE_NUMBER_KING + perspective] - f_king) % SQ_NB);
			for (int k = n - 1; k >= 0; --k) {
				const auto& dp = chain[k]->dirtyPiece;
				for (int i = 0; i < dp.dirty_num; ++i) {
					if (dp.pieceNo[i] >= PIECE_NUMBER_KING) continue;
					sub(static_cast<IndexType>(fe_end) * static_cast<IndexType>(sq_k) + static_cast<BonaPiece>(dp.changed_piece[i].old_piece.from[perspective]));
					add(static_cast<IndexType>(fe_end) * static_cast<IndexType>(sq_k) + static_cast<BonaPiece>(dp.changed_piece[i].new_piece.from[perspective]));
				}
			}
""", """			// same index rule as HalfKP<kFriend>::AppendChangedIndices with the current king square (it did not move)
			const BonaPiece* pieces = (perspective == BLACK) ? pos.eval_list()->piece_list_fb() : pos.eval_list()->piece_list_fw();
			const Square sq_k = static_cast<Square>((pieces[PIECE_NUMBER_KING + perspective] - f_king) % SQ_NB);
			IndexType subs[2 * kMaxBack], adds[2 * kMaxBack];
			int ns = 0, na = 0;
			for (int k = n - 1; k >= 0; --k) {
				const auto& dp = chain[k]->dirtyPiece;
				for (int i = 0; i < dp.dirty_num; ++i) {
					if (dp.pieceNo[i] >= PIECE_NUMBER_KING) continue;
					subs[ns++] = static_cast<IndexType>(fe_end) * static_cast<IndexType>(sq_k) + static_cast<BonaPiece>(dp.changed_piece[i].old_piece.from[perspective]);
					adds[na++] = static_cast<IndexType>(fe_end) * static_cast<IndexType>(sq_k) + static_cast<BonaPiece>(dp.changed_piece[i].new_piece.from[perspective]);
				}
			}
			apply_changes(accumulator.accumulation[perspective][0], anc.accumulation[perspective][0], subs, ns, adds, na);
""")
    # C's cache
    rp("""		if (e.owner != this || e.loads != loads) {
			std::memcpy(e.acc, biases_, kHalfDimensions * sizeof(BiasType));
			for (int i = 0; i < PIECE_NUMBER_KING; ++i) add(base + pieces[i]);
			std::memcpy(e.pieces, pieces, sizeof(e.pieces));
			e.owner = this;
			e.loads = loads;
		} else {
			for (int i = 0; i < PIECE_NUMBER_KING; ++i)
				if (e.pieces[i] != pieces[i]) {
					sub(base + e.pieces[i]);
					add(base + pieces[i]);
					e.pieces[i] = pieces[i];
				}
		}
""", """		IndexType subs[PIECE_NUMBER_KING], adds[PIECE_NUMBER_KING];
		int ns = 0, na = 0;
		if (e.owner != this || e.loads != loads) {
			for (int i = 0; i < PIECE_NUMBER_KING; ++i) adds[na++] = base + pieces[i];
			apply_changes(e.acc, biases_, subs, 0, adds, na);
			std::memcpy(e.pieces, pieces, sizeof(e.pieces));
			e.owner = this;
			e.loads = loads;
		} else {
			for (int i = 0; i < PIECE_NUMBER_KING; ++i)
				if (e.pieces[i] != pieces[i]) {
					subs[ns++] = base + e.pieces[i];
					adds[na++] = base + pieces[i];
					e.pieces[i] = pieces[i];
				}
			apply_changes(e.acc, e.acc, subs, ns, adds, na);
		}
		(void)add; (void)sub;
""")
    # update_accumulator
    a = t.index("			for (Color perspective : {BLACK, WHITE}) {\n#if defined(VECTOR)\n				constexpr IndexType kNumChunks = kHalfDimensions / (sizeof(vec_t) / sizeof(BiasType));\n				auto accumulation              = reinterpret_cast<vec_t*>(&accumulator.accumulation[perspective][i][0]);")
    b = t.index("		accumulator.computed_accumulation = true;\n		// Stockfishでは fc27d15(2020-09-07) にcomputed_scoreが排除されているので確認\n		accumulator.computed_score = false;\n	}\n\n	// parameter type")
    t = t[:a] + """			static_assert(kRefreshTriggers.size() == 1);
			for (Color perspective : {BLACK, WHITE}) {
				// binbo: one pass over register tiles (same sums as the original copy + per-feature passes)
				const BiasType* src = reset[perspective] ? biases_ : prev_accumulator.accumulation[perspective][i];
				apply_changes(accumulator.accumulation[perspective][i], src,
				              removed_indices[perspective].begin(), reset[perspective] ? 0 : int(removed_indices[perspective].size()),
				              added_indices[perspective].begin(), int(added_indices[perspective].size()));
			}
		}

""" + t[b:]
    f.write_text(t, encoding="utf-8")
if "D" in which:
    g = S / "eval/nnue/layers/affine_transform_sparse_input.h"
    t = g.read_text(encoding="utf-8")
    old = """            for (IndexType k = 0; k < kNumRegs; ++k)
                acc[k] = biasvec[k];

            for (IndexType j = 0; j < count; ++j)
            {
                const auto    i  = nnz[j];
                const __m256i in = _mm256_set1_epi32(input32[i]);
                const auto    col =
                reinterpret_cast<const __m256i*>(&weights_[i * kOutputDimensions * kChunkSize]);
                for (IndexType k = 0; k < kNumRegs; ++k)
                    Simd::m256_add_dpbusd_epi32(acc[k], in, col[k]);
            }
"""
    assert t.count(old) == 1
    t = t.replace(old, """            for (IndexType k = 0; k < kNumRegs; ++k)
                acc[k] = biasvec[k];

            // binbo: 4 independent accumulators (the single dependency chain was latency-bound); int32 wrapping adds,
            // so the result is bit-identical to the original loop.
            __m256i acc1[kNumRegs], acc2[kNumRegs], acc3[kNumRegs];
            for (IndexType k = 0; k < kNumRegs; ++k)
                acc1[k] = acc2[k] = acc3[k] = _mm256_setzero_si256();
            auto col_of = [&](IndexType i) {
                return reinterpret_cast<const __m256i*>(&weights_[i * kOutputDimensions * kChunkSize]); };
            IndexType j = 0;
            for (; j + 4 <= count; j += 4)
            {
                const auto i0 = nnz[j], i1 = nnz[j + 1], i2 = nnz[j + 2], i3 = nnz[j + 3];
                const __m256i in0 = _mm256_set1_epi32(input32[i0]), in1 = _mm256_set1_epi32(input32[i1]);
                const __m256i in2 = _mm256_set1_epi32(input32[i2]), in3 = _mm256_set1_epi32(input32[i3]);
                const auto c0 = col_of(i0), c1 = col_of(i1), c2 = col_of(i2), c3 = col_of(i3);
                for (IndexType k = 0; k < kNumRegs; ++k)
                {
                    Simd::m256_add_dpbusd_epi32(acc[k], in0, c0[k]);
                    Simd::m256_add_dpbusd_epi32(acc1[k], in1, c1[k]);
                    Simd::m256_add_dpbusd_epi32(acc2[k], in2, c2[k]);
                    Simd::m256_add_dpbusd_epi32(acc3[k], in3, c3[k]);
                }
            }
            for (; j < count; ++j)
            {
                const auto    i  = nnz[j];
                const __m256i in = _mm256_set1_epi32(input32[i]);
                const auto    col = col_of(i);
                for (IndexType k = 0; k < kNumRegs; ++k)
                    Simd::m256_add_dpbusd_epi32(acc[k], in, col[k]);
            }
            for (IndexType k = 0; k < kNumRegs; ++k)
                acc[k] = _mm256_add_epi32(_mm256_add_epi32(acc[k], acc1[k]), _mm256_add_epi32(acc2[k], acc3[k]));
""")
    g.write_text(t, encoding="utf-8")
print("patched", which)
