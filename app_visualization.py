#!/usr/bin/env python3
"""蒸馏 BERT 可视化界面 — ONNX GPU 加速 + 投影层 + 异常优化"""

import os
import tempfile
import numpy as np
from transformers import AutoTokenizer
import gradio as gr

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DIR = os.path.dirname(os.path.abspath(__file__))

print("加载模型...")

from optimized_inference import OptimizedBERT

engine = OptimizedBERT(use_gpu=True)
tokenizer = engine.tokenizer
device_info = f"GPU ({engine._get_provider_names()[0]})" if engine.use_gpu else "CPU"


def extract_features(text):
    f = engine.infer(text)
    return f[0, 0, :], f[0]


def compute_similarity(text1, text2):
    return engine.similarity(text1, text2)


print(f"✓ {device_info}")


def _save_plot():
    path = os.path.join(tempfile.gettempdir(), f"bert_viz_{os.getpid()}_{id(plt.gcf())}.png")
    plt.savefig(path, dpi=80, bbox_inches='tight')
    plt.close()
    return path


def visualize_features(feature, title="特征向量"):
    if feature is None:
        return None
    arr = np.asarray(feature).flatten()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.bar(range(min(50, len(arr))), arr[:50], color='steelblue', alpha=0.7)
    ax1.set_title(f'{title} (前50维)')
    ax1.grid(True, alpha=0.3)
    ax2.hist(arr, bins=50, color='coral', alpha=0.7, edgecolor='black')
    ax2.set_title(f'{title} 分布')
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    return _save_plot()


def visualize_all_features(features, title="所有Token特征"):
    if features is None or len(features.shape) < 2:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    im = ax1.imshow(features.T, aspect='auto', cmap='viridis')
    ax1.set_title(f'{title} 热力图')
    plt.colorbar(im, ax=ax1)
    ax2.plot(features.mean(axis=0), 'b-', alpha=0.7, linewidth=0.8)
    ax2.set_title('平均特征')
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    return _save_plot()


def process_single_text(text):
    if not text or not text.strip():
        return "请输入文本", None, None, None, None
    if len(text) > 512:
        return "文本过长", None, None, None, None
    try:
        CLS, all_f = extract_features(text)
        mean_f = all_f.mean(axis=0)
        info = (
            f"✓ 特征提取成功\n"
            f"• Token 数量: {len(all_f)}\n"
            f"• CLS 维度: {CLS.shape}\n"
            f"• 投影层: 启用 (512→768)\n"
            f"• 异常优化: 启用 (检测+插值+平滑)\n"
            f"• 设备: {device_info}"
        )
        return (info,
                visualize_features(CLS, "CLS 特征向量"),
                visualize_features(mean_f, "平均特征向量"),
                visualize_all_features(all_f, "所有 Token 特征"),
                [["CLS 特征", list(CLS.shape), "文本分类"],
                 ["平均特征", list(mean_f.shape), "通用表示"],
                 ["Token 特征", list(all_f.shape), "序列标注"]])
    except Exception as e:
        return f"错误: {e}", None, None, None, None


def calculate_similarity(text1, text2):
    if not text1 or not text2:
        return "请输入两个文本", None
    try:
        sim = compute_similarity(text1, text2)
        fig, ax = plt.subplots(figsize=(6, 5))
        c = 'green' if sim > 0.7 else 'orange' if sim > 0.4 else 'red'
        ax.bar(['相似度'], [sim], color=c, alpha=0.7, width=0.5)
        ax.set_ylim(0, 1)
        ax.axhline(y=0.7, color='green', linestyle='--', alpha=0.5, label='高 (>0.7)')
        ax.axhline(y=0.4, color='orange', linestyle='--', alpha=0.5, label='中 (0.4-0.7)')
        ax.axhline(y=sim, color='blue', linestyle='-', alpha=0.8, label=f'{sim:.4f}')
        ax.legend()
        plt.tight_layout()
        level = "高相似" if sim > 0.7 else "中等相似" if sim > 0.4 else "低相似"
        return (f"✓ 相似度: {sim:.4f} ({level})\n• 设备: {device_info}",
                _save_plot())
    except Exception as e:
        return f"错误: {e}", None


with gr.Blocks(title="蒸馏 BERT 可视化 (GPU)") as demo:
    gr.Markdown("""
    # 🚀 蒸馏 BERT 模型可视化
    
    ONNX INT8 量化 + GPU 加速 + 投影层 + 异常优化
    """)

    with gr.Tabs():
        with gr.Tab("特征提取"):
            with gr.Row():
                with gr.Column(scale=1):
                    text_input = gr.Textbox(label="输入文本", placeholder="中文文本...", lines=3)
                    btn = gr.Button("提取特征", variant="primary")
                with gr.Column(scale=2):
                    info = gr.Textbox(label="信息", lines=8)
            with gr.Row():
                cls_plot = gr.Image(label="CLS 特征", type="filepath")
                mean_plot = gr.Image(label="平均特征", type="filepath")
            all_plot = gr.Image(label="Token 热力图", type="filepath")
            table = gr.Dataframe(headers=["类型", "维度", "用途"], label="汇总")

            btn.click(process_single_text, [text_input],
                      [info, cls_plot, mean_plot, all_plot, table])
            gr.Examples(["你好，这是一个测试句子。",
                         "BERT 模型蒸馏是一种有效的模型压缩方法。",
                         "人工智能正在改变世界。"], [text_input])

        with gr.Tab("相似度"):
            with gr.Row():
                with gr.Column():
                    t1 = gr.Textbox(label="文本 1", lines=2)
                    t2 = gr.Textbox(label="文本 2", lines=2)
                    sim_btn = gr.Button("计算相似度", variant="primary")
                with gr.Column():
                    sim_info = gr.Textbox(label="结果", lines=6)
                    sim_plot = gr.Image(label="可视化", type="filepath")
            sim_btn.click(calculate_similarity, [t1, t2], [sim_info, sim_plot])
            gr.Examples([["我喜欢机器学习", "我对深度学习感兴趣"],
                         ["今天天气很好", "外面正在下雨"],
                         ["自然语言处理很有趣", "NLP 是 AI 的重要领域"]], [t1, t2])

    gr.Markdown("---\n**30.65M 参数 | INT8 29.4MB | GPU 加速**")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
