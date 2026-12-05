"""
Apple Silicon MLX 4-bit Small Language Model inference engine with:
  1. Deterministic greedy decoding (`temp=0.0`), both single-query (`answer_query`)
     and length-bucketed batched execution (`answer_batch` via `mlx_lm.batch_generate`).
  2. Exact deterministic `(context, question)` memoization within a model session.
  3. Calibrated online `batch_size=1` hardware latency profiling on Apple M6 Unified Memory.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import batch_generate, generate, load
from mlx_lm.sample_utils import make_sampler
from scipy.optimize import nnls

SYSTEM_QA_PROMPT = (
    "You are a precise factual question-answering assistant. "
    "Answer the question concisely using ONLY the exact entity, name, number, date, "
    "or 'yes'/'no' supported by the provided context. "
    "Output ONLY the short final answer phrase with no explanation."
)


@dataclass
class GenerationResult:
    answer_text: str
    prompt_tokens: int
    context_tokens: int
    completion_tokens: int
    latency_ms: float
    peak_memory_gb: float


class MLXLocalSLMEngine:
    """Manages local 4-bit MLX Small Language Models on Apple Unified Memory."""

    def __init__(self, model_repo: str, calibrate_online_latency: bool = True):
        self.model_repo = model_repo
        self.model, self.tokenizer = load(model_repo)
        self.sampler = make_sampler(temp=0.0)
        self._cache: Dict[Tuple[str, str], GenerationResult] = {}
        self._warmup()
        self.lat_coef = (
            self._calibrate_online_latency_curve()
            if calibrate_online_latency
            else np.array([25.0, 0.18, 2.5e-5, 12.0])
        )

    def _warmup(self) -> None:
        prompt = self.build_chat_prompt(
            "Paris is the capital of France.", "What is the capital of France?"
        )
        _ = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=8,
            sampler=self.sampler,
            verbose=False,
        )
        mx.eval(mx.zeros((1,)))

    def _calibrate_online_latency_curve(self) -> np.ndarray:
        """
        Measures real `batch_size=1` online execution latency on Apple Silicon across 7
        context lengths (0 to ~2,100 tokens), taking the median over 3 synchronized runs
        and fitting a non-negative quadratic profile via NNLS:
        ms(L_prompt, L_gen) = c0 + c1 * L_prompt + c2 * L_prompt^2 + c3 * L_gen.
        """
        base_sent = "Christopher Nolan directed the science fiction film Inception in 2010. "
        lengths_repeats = [0, 8, 20, 40, 75, 115, 165]
        rows_x = []
        rows_y = []
        for rep in lengths_repeats:
            ctx = (base_sent * rep).strip()
            p_str = self.build_chat_prompt(ctx, "Who directed Inception in 2010?")
            p_len = len(self.tokenizer.encode(p_str, add_special_tokens=False))
            trial_ms = []
            g_len = 1
            for _ in range(3):
                mx.eval(mx.zeros((1,)))
                t0 = time.perf_counter()
                out = generate(
                    self.model,
                    self.tokenizer,
                    prompt=p_str,
                    max_tokens=12,
                    sampler=self.sampler,
                    verbose=False,
                )
                mx.eval(mx.zeros((1,)))
                t1 = time.perf_counter()
                g_len = max(1, self.count_tokens(out))
                trial_ms.append((t1 - t0) * 1000.0)
            rows_x.append([1.0, float(p_len), float(p_len ** 2), float(g_len)])
            rows_y.append(float(np.median(trial_ms)))

        x_mat = np.asarray(rows_x, dtype=np.float64)
        y_vec = np.asarray(rows_y, dtype=np.float64)
        # Rescale columns before NNLS for numerical conditioning, then unscale
        scales = np.maximum(np.max(x_mat, axis=0), 1.0)
        coef_scaled, _ = nnls(x_mat / scales, y_vec)
        return coef_scaled / scales

    def estimate_online_ms(self, prompt_tokens: int, completion_tokens: int) -> float:
        c0, c1, c2, c3 = self.lat_coef
        est = c0 + c1 * prompt_tokens + c2 * (prompt_tokens ** 2) + c3 * completion_tokens
        return float(max(18.0, est))

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def build_chat_prompt(self, context: str, question: str) -> str:
        if context and context.strip():
            user_msg = (
                f"Context:\n{context.strip()}\n\n"
                f"Question: {question.strip()}\n"
                f"Short Answer:"
            )
        else:
            user_msg = (
                f"Answer the following question with ONLY the concise short answer phrase "
                f"(entity, date, number, or yes/no) and no explanation.\n\n"
                f"Question: {question.strip()}\n"
                f"Short Answer:"
            )

        messages = [
            {"role": "system", "content": SYSTEM_QA_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def answer_query(
        self,
        context: str,
        question: str,
        max_new_tokens: int = 20,
    ) -> GenerationResult:
        """Direct single-query (`batch_size=1`) execution with exact wall-clock timing."""
        prompt_str = self.build_chat_prompt(context, question)
        prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        ctx_tokens = self.count_tokens(context) if context else 0

        try:
            mx.reset_peak_memory()
        except Exception:
            pass

        t0 = time.perf_counter()
        out_text = generate(
            self.model,
            self.tokenizer,
            prompt=prompt_str,
            max_tokens=max_new_tokens,
            sampler=self.sampler,
            verbose=False,
        )
        t1 = time.perf_counter()

        comp_tokens = max(1, self.count_tokens(out_text))
        try:
            peak_gb = float(mx.get_peak_memory()) / (1024.0 ** 3)
        except Exception:
            peak_gb = 0.0

        res = GenerationResult(
            answer_text=out_text.strip(),
            prompt_tokens=len(prompt_ids),
            context_tokens=ctx_tokens,
            completion_tokens=comp_tokens,
            latency_ms=(t1 - t0) * 1000.0,
            peak_memory_gb=peak_gb,
        )
        self._cache[(context, question)] = res
        return res

    def answer_batch(
        self,
        contexts: Sequence[str],
        questions: Sequence[str],
        max_new_tokens: int = 20,
        batch_size: int = 24,
    ) -> List[GenerationResult]:
        """
        Length-sorted batched greedy decoding via `mlx_lm.batch_generate` with
        deterministic memoization for identical `(context, question)` pairs.
        """
        n = len(questions)
        results: List[GenerationResult | None] = [None] * n
        uncached_map: Dict[Tuple[str, str], List[int]] = {}

        for i, (ctx, q) in enumerate(zip(contexts, questions)):
            key = (ctx, q)
            if key in self._cache:
                results[i] = self._cache[key]
            else:
                uncached_map.setdefault(key, []).append(i)

        if uncached_map:
            unique_keys = list(uncached_map.keys())
            prepared = []
            for u_idx, (ctx, q) in enumerate(unique_keys):
                p_str = self.build_chat_prompt(ctx, q)
                p_ids = self.tokenizer.encode(p_str, add_special_tokens=False)
                c_toks = self.count_tokens(ctx) if ctx else 0
                prepared.append((len(p_ids), u_idx, ctx, q, p_ids, c_toks))

            # Sort by prompt token count and adapt batch size so total tokens <= ~10k (prevents Metal KV thrashing)
            prepared.sort(key=lambda x: x[0])

            idx_ptr = 0
            while idx_ptr < len(prepared):
                peek_len = max(1, prepared[min(len(prepared) - 1, idx_ptr + 7)][0])
                dyn_bs = max(4, min(batch_size, 11000 // peek_len))
                chunk = prepared[idx_ptr : idx_ptr + dyn_bs]
                idx_ptr += len(chunk)
                batch_pids = [item[4] for item in chunk]
                resp = batch_generate(
                    self.model,
                    self.tokenizer,
                    prompts=batch_pids,
                    max_tokens=max_new_tokens,
                    sampler=self.sampler,
                    verbose=False,
                )
                try:
                    peak_gb = float(mx.get_peak_memory()) / (1024.0 ** 3)
                except Exception:
                    peak_gb = 0.0

                for item, txt in zip(chunk, resp.texts):
                    p_len, _, ctx, q, _, c_toks = item
                    clean_txt = (txt or "").strip()
                    comp_toks = max(1, self.count_tokens(clean_txt))
                    est_ms = self.estimate_online_ms(p_len, comp_toks)
                    gres = GenerationResult(
                        answer_text=clean_txt,
                        prompt_tokens=p_len,
                        context_tokens=c_toks,
                        completion_tokens=comp_toks,
                        latency_ms=est_ms,
                        peak_memory_gb=peak_gb,
                    )
                    self._cache[(ctx, q)] = gres
                    for orig_i in uncached_map[(ctx, q)]:
                        results[orig_i] = gres

        return [r for r in results if r is not None]

    def unload(self) -> None:
        self._cache.clear()
        del self.model
        del self.tokenizer
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass
