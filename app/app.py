import gradio as gr
import nltk
from transformers import pipeline

nltk.download("punkt", quiet=True); nltk.download("punkt_tab", quiet=True)
MODEL_ID = "datalab-comp-ynov/s09-resume-articles-groupeA"  # à adapter
summarizer = pipeline("summarization", model=MODEL_ID)

def resumer(texte):
    out = summarizer(texte, max_new_tokens=96, num_beams=4, no_repeat_ngram_size=3, truncation=True)[0]["summary_text"]
    return " ".join(nltk.sent_tokenize(out, language="french")[:3])

gr.Interface(
    fn=resumer,
    inputs=gr.Textbox(lines=14, label="Article"),
    outputs=gr.Textbox(label="Résumé (3 phrases max)"),
    title="Résumé d'articles tech en français",
    description="Résumer en 3 phrases un article tech. Bon terrain pour comparer métriques automatiques et avis humain. Toujours relire : le modèle peut inventer des informations.",
).launch()
