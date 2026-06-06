import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gradio as gr
import torch

SYSTEM_PROMPT = """You are an expert stock market technical analyst with deep knowledge 
of candlestick patterns, chart patterns, indicators, and price action trading. 
Analyze the given trading chart and answer clearly with structured, actionable insights."""

def analyze_chart(image, question, history):
    if image is None:
        return history + [{"role": "assistant", "content": "⚠️ Please upload a trading chart image first."}], history, ""

    if not question.strip():
        return history + [{"role": "assistant", "content": "⚠️ Please type a question."}], history, ""

    try:
        # Free memory before each inference
        torch.cuda.empty_cache()

        messages = []

        # Only keep last 2 turns to save memory
        recent_history = history[-4:] if len(history) > 4 else history
        for turn in recent_history:
            messages.append({
                "role": turn["role"],
                "content": [{"type": "text", "text": turn["content"]}]
            })

        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": SYSTEM_PROMPT + "\n\n" + question}
            ]
        })

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = processor(
            text=[text],
            images=[image],
            return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=400,         # reduced from 600
                temperature=0.3,
                do_sample=True,
                repetition_penalty=1.1
            )

        generated = output_ids[:, inputs["input_ids"].shape[1]:]
        response  = processor.batch_decode(generated, skip_special_tokens=True)[0]

        # Free memory after inference
        del inputs, output_ids, generated
        torch.cuda.empty_cache()

        new_history = history + [
            {"role": "user",      "content": question},
            {"role": "assistant", "content": response}
        ]
        return new_history, new_history, ""

    except Exception as e:
        torch.cuda.empty_cache()
        err = f"❌ Error: {str(e)}"
        new_history = history + [
            {"role": "user",      "content": question},
            {"role": "assistant", "content": err}
        ]
        return new_history, new_history, ""


def clear_all():
    torch.cuda.empty_cache()
    return None, [], [], ""


with gr.Blocks(
    title="📈 Trading Chart Analyst",
    theme=gr.themes.Soft(),
    css="""
        #title    { text-align: center; margin-bottom: 4px; }
        #subtitle { text-align: center; color: #888; font-size: 14px; margin-bottom: 20px; }
        #chatbox  { height: 500px; }
    """
) as demo:

    gr.Markdown("# 📈 Trading Chart Analyst", elem_id="title")
    gr.Markdown(
        "Upload any trading chart · Ask questions · Get expert AI analysis powered by **Qwen2.5-VL 7B**",
        elem_id="subtitle"
    )

    history_state = gr.State([])

    with gr.Row():

        with gr.Column(scale=1):
            image_input = gr.Image(
                type="pil",
                label="📊 Upload Trading Chart",
                height=340
            )
            gr.Markdown(
                "<small>💡 Upload a screenshot from TradingView, Zerodha, Groww, or any charting platform.</small>"
            )
            clear_btn = gr.Button("🗑️ Clear All", variant="stop", size="sm")

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(
                label="💬 Analysis",
                elem_id="chatbox",
                bubble_full_width=False,
                avatar_images=("👤", "🤖"),
                height=500,
                type="messages"
            )

            with gr.Row():
                question_input = gr.Textbox(
                    placeholder="Ask anything about the chart...",
                    label="",
                    scale=5,
                    lines=1
                )
                send_btn = gr.Button("Send ▶", variant="primary", scale=1)

            gr.Markdown(
                "<small>💡 Tip: Ask follow-up questions like 'explain more' or 'what timeframe suits this?'</small>"
            )

    send_btn.click(
        fn=analyze_chart,
        inputs=[image_input, question_input, history_state],
        outputs=[chatbot, history_state, question_input]
    )

    question_input.submit(
        fn=analyze_chart,
        inputs=[image_input, question_input, history_state],
        outputs=[chatbot, history_state, question_input]
    )

    clear_btn.click(
        fn=clear_all,
        outputs=[image_input, chatbot, history_state, question_input]
    )

demo.launch(share=True, debug=True)
