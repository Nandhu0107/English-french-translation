import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained("mt_en_fr-final")
model = AutoModelForSeq2SeqLM.from_pretrained("mt_en_fr-final").to(device)
model.eval()

def translate(text):
    if not text.strip():
        return "Please enter some text to translate."
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=128, num_beams=4)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

gr.Interface(
    fn=translate,
    inputs=gr.Textbox(lines=4, label="Enter English text"),
    outputs=gr.Textbox(lines=4, label="French translation"),
    title="English to French Translation"
).launch()

