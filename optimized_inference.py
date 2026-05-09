#!/usr/bin/env python3
"""蒸馏 BERT 推理引擎 — ONNX + GPU 加速 + 投影层 + 异常优化"""

import os
import time
import torch
import numpy as np
from transformers import AutoTokenizer
from collections import OrderedDict
import onnxruntime as ort


def _get_providers(prefer_gpu=True):
    providers = []
    if prefer_gpu:
        try:
            if 'CUDAExecutionProvider' in ort.get_available_providers():
                providers.append(('CUDAExecutionProvider', {'device_id': 0}))
                print("✓ NVIDIA GPU (CUDA)")
        except Exception:
            pass
        if not providers:
            try:
                if 'DmlExecutionProvider' in ort.get_available_providers():
                    providers.append('DmlExecutionProvider')
                    print("✓ GPU (DirectML)")
            except Exception:
                pass
    if not providers:
        providers.append('CPUExecutionProvider')
        print("✓ CPU")
    return providers


def _detect_outliers_zscore(data, threshold=3.0):
    mean, std = np.mean(data), np.std(data)
    if std < 1e-8:
        return np.zeros(len(data), dtype=bool)
    return np.abs((data - mean) / std) > threshold


def _correct_outliers_interpolate(data, mask):
    from scipy.interpolate import interp1d
    valid = ~mask
    if valid.sum() < 2:
        return data.copy()
    x, xv = np.arange(len(data)), np.arange(len(data))[valid]
    f = interp1d(xv, data[valid], kind='linear', fill_value='extrapolate')
    out = data.copy()
    out[mask] = f(x[mask])
    return out


def _smooth_gaussian(data, sigma=1.0):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(data, sigma=sigma)


def _outlier_smooth(features, threshold=3.0, sigma=1.0):
    cls = features[0, 0, :].copy()
    mask = _detect_outliers_zscore(cls, threshold)
    if mask.any():
        cls = _correct_outliers_interpolate(cls, mask)
    features[0, 0, :] = _smooth_gaussian(cls, sigma)
    return features


class OptimizedBERT:
    def __init__(self, model_path=None, use_gpu=True,
                 use_projection=True, use_outlier_smooth=True):
        self.dir = os.path.dirname(os.path.abspath(__file__))
        self.tokenizer = AutoTokenizer.from_pretrained(self.dir)

        if model_path is None:
            model_path = os.path.join(self.dir, 'onnx_models', 'bert_quantized.onnx')

        self.use_outlier_smooth = use_outlier_smooth

        # 投影层
        self.use_projection = use_projection
        self._proj = None
        if use_projection:
            p = os.path.join(self.dir, 'projection_layer.pt')
            if os.path.exists(p):
                self._proj = torch.load(p, map_location='cpu')
                for v in self._proj.values():
                    v.requires_grad = False
                print("✓ 投影层 (512→768)")
            else:
                self.use_projection = False

        # ONNX Runtime
        providers = _get_providers(use_gpu)
        cpu_count = os.cpu_count() or 4
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True
        opts.execution_mode = ort.ExecutionMode.ORT_PARALLEL
        opts.inter_op_num_threads = min(cpu_count, 8)
        opts.intra_op_num_threads = min(cpu_count, 8)

        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        self.providers = providers

        self.use_gpu = any(
            'CUDA' in p or 'Dml' in p for p in
            [p if isinstance(p, str) else p[0] for p in providers]
        )

        print(f"✓ {'GPU' if self.use_gpu else 'CPU'} | 投影:{self.use_projection} | 平滑:{self.use_outlier_smooth}")

        self._cache = OrderedDict()
        self._stats = {'hits': 0, 'miss': 0, 'n': 0, 't': 0.0}
        self._warmup()

    def _warmup(self):
        inp = self._tokenize("warmup")
        self.session.run(None, {'input_ids': inp['input_ids'], 'attention_mask': inp['attention_mask']})

    def _get_provider_names(self):
        return [p if isinstance(p, str) else p[0] for p in self.providers]

    def _project(self, f):
        if not self.use_projection or self._proj is None:
            return f
        w = self._proj['weight'].numpy()
        b = self._proj['bias'].numpy()
        flat = f.reshape(-1, f.shape[-1])
        return (flat @ w.T + b).reshape(f.shape[0], f.shape[1], -1)

    def _tokenize(self, text, max_len=128):
        k = hash(text)
        if k in self._cache:
            self._stats['hits'] += 1
            self._cache.move_to_end(k)
            return self._cache[k]
        self._stats['miss'] += 1
        inp = self.tokenizer(text, return_tensors='np', padding='max_length',
                             max_length=max_len, truncation=True)
        if len(self._cache) >= 1000:
            self._cache.popitem(last=False)
        self._cache[k] = inp
        return inp

    def infer(self, text, return_time=False):
        inp = self._tokenize(text)
        t0 = time.perf_counter()
        f = self.session.run(None, {'input_ids': inp['input_ids'], 'attention_mask': inp['attention_mask']})[0]
        if self.use_projection:
            f = self._project(f)
        if self.use_outlier_smooth:
            f = _outlier_smooth(f)
        ms = (time.perf_counter() - t0) * 1000
        self._stats['n'] += 1
        self._stats['t'] += ms
        return (f, ms) if return_time else f

    def infer_batch(self, texts, return_time=False):
        inp = self.tokenizer(texts, return_tensors='np', padding='max_length',
                             max_length=128, truncation=True)
        t0 = time.perf_counter()
        f = self.session.run(None, {'input_ids': inp['input_ids'], 'attention_mask': inp['attention_mask']})[0]
        if self.use_projection:
            f = self._project(f)
        if self.use_outlier_smooth:
            f = _outlier_smooth(f)
        ms = (time.perf_counter() - t0) * 1000
        self._stats['n'] += len(texts)
        self._stats['t'] += ms
        return (f, ms) if return_time else f

    def embedding(self, text, pooling='cls'):
        f = self.infer(text)
        if pooling == 'cls':
            return f[0, 0, :]
        if pooling == 'mean':
            return f[0].mean(axis=0)
        return f[0].max(axis=0)

    def similarity(self, text1, text2):
        f = self.infer_batch([text1, text2])
        a, b = f[0, 0, :], f[1, 0, :]
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def stats(self):
        n = self._stats['n']
        return {
            'inferences': n,
            'avg_ms': f"{self._stats['t'] / (n + 1e-8):.2f}",
            'cache_hit': f"{self._stats['hits'] / (self._stats['hits'] + self._stats['miss'] + 1e-8) * 100:.1f}%",
            'gpu': self.use_gpu,
            'projection': self.use_projection,
            'smooth': self.use_outlier_smooth,
        }

    def clear_cache(self):
        self._cache.clear()
