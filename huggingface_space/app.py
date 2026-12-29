"""Gradio web application for Hugging Face Spaces.

Serves three fine-tuned PyTorch classifiers (EfficientNet-B2, EfficientNet-B0, and ViT-B/16)
on the Pizza, Steak, and Sushi dataset with single-model inference and side-by-side comparison.
"""
from __future__ import annotations

from pathlib import Path

import gradio as gr

from model import MODEL_NAMES, compare_all, predict_single

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
EXAMPLE_IMAGES = sorted(str(p) for p in EXAMPLES_DIR.glob("*.jpg"))


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    with gr.Blocks(title="FoodVision Mini — PyTorch Multi-Model Classifier") as demo:
        gr.Markdown(
            """
            # 🍕🥩🍣 FoodVision Mini — Multi-Model PyTorch Classifier
            Classify images of **Pizza**, **Steak**, or **Sushi** using three fine-tuned
            PyTorch transfer-learning models (**EfficientNet-B2**, **EfficientNet-B0**, and **ViT-B/16**).
            """
        )

        with gr.Tab("Single Model Prediction"):
            with gr.Row():
                with gr.Column(scale=1):
                    single_image = gr.Image(type="pil", label="Upload Food Image")
                    model_selector = gr.Dropdown(
                        choices=MODEL_NAMES,
                        value="EfficientNet-B2",
                        label="Select Model",
                    )
                    single_btn = gr.Button("Classify Image", variant="primary")
                with gr.Column(scale=1):
                    single_probs = gr.Label(num_top_classes=3, label="Predicted Class & Confidence")
                    single_time = gr.Number(label="Inference Time (seconds)")
                    single_info = gr.Markdown()

            if EXAMPLE_IMAGES:
                gr.Examples(
                    examples=[[img, "EfficientNet-B2"] for img in EXAMPLE_IMAGES],
                    inputs=[single_image, model_selector],
                    outputs=[single_probs, single_time, single_info],
                    fn=predict_single,
                    cache_examples=False,
                    label="Example Test Images",
                )

            single_btn.click(
                fn=predict_single,
                inputs=[single_image, model_selector],
                outputs=[single_probs, single_time, single_info],
            )
            model_selector.change(
                fn=predict_single,
                inputs=[single_image, model_selector],
                outputs=[single_probs, single_time, single_info],
            )

        with gr.Tab("Compare All 3 Models"):
            with gr.Row():
                with gr.Column(scale=1):
                    compare_image = gr.Image(type="pil", label="Upload Food Image")
                    compare_btn = gr.Button("Compare All 3 Models", variant="primary")
                with gr.Column(scale=2):
                    comparison_table = gr.Dataframe(
                        headers=[
                            "Model",
                            "Top Prediction",
                            "Confidence",
                            "Latency (ms)",
                            "Size (MB)",
                            "Params",
                        ],
                        datatype=["str", "str", "str", "number", "number", "str"],
                        label="Side-by-Side Benchmark",
                        interactive=False,
                    )

            with gr.Row():
                effnetb2_label = gr.Label(num_top_classes=3, label="EfficientNet-B2")
                effnetb0_label = gr.Label(num_top_classes=3, label="EfficientNet-B0")
                vit_label = gr.Label(num_top_classes=3, label="ViT-B/16")

            if EXAMPLE_IMAGES:
                gr.Examples(
                    examples=[[img] for img in EXAMPLE_IMAGES],
                    inputs=[compare_image],
                    outputs=[comparison_table, effnetb2_label, effnetb0_label, vit_label],
                    fn=compare_all,
                    cache_examples=False,
                    label="Example Test Images",
                )

            compare_btn.click(
                fn=compare_all,
                inputs=[compare_image],
                outputs=[comparison_table, effnetb2_label, effnetb0_label, vit_label],
            )

        gr.Markdown(
            "Built with PyTorch, Torchvision, and Gradio. "
            "Models are lazily loaded on first use for fast startup."
        )

    return demo


if __name__ == "__main__":
    build_demo().launch()
