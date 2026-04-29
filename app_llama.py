import gradio as gr
import torch, re, json, pickle, faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from peft import PeftModel
from sentence_transformers import SentenceTransformer

BASE_MODEL   = "/home/dk/Ayman/medical_qa_thesis/models/modelscope/Meta-Llama-3-8B-Instruct"
SFT_ADAPTER  = "/home/dk/Ayman/medical_qa_thesis/results/llama_l2_sft_30k/lora_adapter"
EMBED_MODEL  = "/home/b421/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"
INDEX_DIR    = "/home/dk/Ayman/medical_qa_thesis/results/e4_index_large"
VALID        = {"A","B","C","D"}

class OnlyABCDProcessor(LogitsProcessor):
    def __init__(self, ids): self.ids = set(ids)
    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        mask[:, list(self.ids)] = 0
        return scores + mask

def get_allowed_ids(tok):
    allowed = set()
    for c in ["A","B","C","D"," A"," B"," C"," D","\nA","\nB","\nC","\nD"]:
        ids = tok.encode(c, add_special_tokens=False)
        if len(ids)==1: allowed.add(ids[0])
    return sorted(list(allowed))

def extract_choice(text):
    if not text: return None
    t = text.strip().upper()
    if t in VALID: return t
    m = re.search(r'\b([ABCD])\b', t)
    return m.group(1) if m else None

def predict_with_conf(model, prompt):
    inputs = tokenizer(prompt, return_tensors="pt",
                      truncation=True, max_length=1024).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                             logits_processor=processor,
                             pad_token_id=tokenizer.eos_token_id)
        pred   = extract_choice(tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
        output = model(**inputs, return_dict=True)
        logits = output.logits[0, -1, :]
    scores = {}
    for letter in ["A","B","C","D"]:
        for prefix in [" ","","\n"]:
            ids = tokenizer.encode(prefix+letter, add_special_tokens=False)
            if len(ids)==1 and ids[0] in set(allowed_ids):
                scores[letter] = logits[ids[0]].item()
                break
        if letter not in scores: scores[letter] = 0.0
    max_s = max(scores.values())
    exp_s = {k: np.exp(v-max_s) for k,v in scores.items()}
    total = sum(exp_s.values())
    probs = {k: v/total for k,v in exp_s.items()}
    if pred is None: pred = max(probs, key=probs.get)
    return pred, probs

def format_conf(probs, pred):
    text = ""
    for letter in ["A","B","C","D"]:
        p   = probs.get(letter, 0.25)
        bar = "█"*int(p*20) + "░"*(20-int(p*20))
        arr = " <-- predicted" if letter==pred else ""
        text += f"{letter}: {bar} {p*100:.1f}%{arr}\n"
    return text

def reliability(probs, pred):
    conf = probs.get(pred, 0)
    if conf > 0.75: return f"HIGH confidence ({conf*100:.1f}%)"
    elif conf > 0.5: return f"MEDIUM confidence ({conf*100:.1f}%)"
    else: return f"LOW confidence ({conf*100:.1f}%) — verify this answer"

def retrieve(query, top_k=3):
    q_emb   = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    _, idxs = index.search(q_emb.astype("float32"), top_k)
    return [{"prompt":corpus[int(i)]["prompt"],"answer":corpus[int(i)]["answer"]}
            for i in idxs[0]]

def build_prompt(q, a, b, c, d, refs=None):
    if refs:
        parts = ["You are a medical expert. Use references to help answer.\n"]
        for i,ex in enumerate(refs[:2],1):
            parts.append(f"Reference {i}: {ex['prompt'][:150]}... Answer: {ex['answer']}")
        parts.append(f"\nQuestion:\n{q}\n\nOptions:\nA) {a}\nB) {b}\nC) {c}\nD) {d}\n\nAnswer with only A, B, C, or D.\nAnswer:")
        return "\n".join(parts)
    return (f"You are a medical expert.\n\nQuestion:\n{q}\n\nOptions:\n"
            f"A) {a}\nB) {b}\nC) {c}\nD) {d}\n\nAnswer with only A, B, C, or D.\nAnswer:")

def gen_explanation(q, a, b, c, d, pred, refs):
    ref_text = f"\nSimilar: {refs[0]['prompt'][:150]}... Answer: {refs[0]['answer']}" if refs else ""
    prompt = (f"You are a medical expert. Explain in 2-3 sentences why the answer is {pred}.\n\n"
              f"Question: {q}\nOptions: A) {a} B) {b} C) {c} D) {d}\n"
              f"Answer: {pred}{ref_text}\n\nExplanation:")
    inputs = tokenizer(prompt, return_tensors="pt",
                      truncation=True, max_length=1024).to(ft_model.device)
    with torch.no_grad():
        out = ft_model.generate(**inputs, max_new_tokens=120, do_sample=True,
                                temperature=0.7, top_p=0.9,
                                pad_token_id=tokenizer.eos_token_id)
    decoded = tokenizer.decode(out[0], skip_special_tokens=True)
    return decoded[len(prompt):].strip()

print("Loading tokenizer...")
tokenizer   = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
allowed_ids = get_allowed_ids(tokenizer)
processor   = LogitsProcessorList([OnlyABCDProcessor(allowed_ids)])

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)

print("Loading LLaMA BASE model...")
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
base_model.eval()

print("Loading LLaMA FINE-TUNED model (separate instance)...")
ft_base  = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
ft_model = PeftModel.from_pretrained(ft_base, SFT_ADAPTER)
ft_model.eval()
print("Both LLaMA models loaded independently!")

print("Loading RAG...")
embedder = SentenceTransformer(EMBED_MODEL)
index    = faiss.read_index(f"{INDEX_DIR}/medmcqa_full.faiss")
with open(f"{INDEX_DIR}/corpus.pkl","rb") as f:
    corpus = pickle.load(f)
print(f"RAG ready: {index.ntotal} entries")

def answer_mcq(question, opt_a, opt_b, opt_c, opt_d, correct_answer, use_rag):
    try:
        if not question.strip(): return ("Please enter a question.",)*11
        if not all([opt_a.strip(),opt_b.strip(),opt_c.strip(),opt_d.strip()]):
            return ("Please fill in all four options.",)*11
        opts    = {"A":opt_a,"B":opt_b,"C":opt_c,"D":opt_d}
        correct = correct_answer.strip().upper() if correct_answer.strip().upper() in VALID else None
        refs    = retrieve(question) if use_rag else []

        base_pred, base_probs = predict_with_conf(base_model, build_prompt(question,opt_a,opt_b,opt_c,opt_d))
        base_result = f"Predicted: {base_pred}) {opts.get(base_pred,'?')}"
        base_conf   = format_conf(base_probs, base_pred)
        base_rel    = reliability(base_probs, base_pred)
        base_status = ("CORRECT" if base_pred==correct else f"WRONG — correct answer is {correct}) {opts.get(correct,'')}") if correct else ""

        ft_pred, ft_probs = predict_with_conf(ft_model, build_prompt(question,opt_a,opt_b,opt_c,opt_d,refs if use_rag else None))
        ft_result = f"Predicted: {ft_pred}) {opts.get(ft_pred,'?')}"
        ft_conf   = format_conf(ft_probs, ft_pred)
        ft_rel    = reliability(ft_probs, ft_pred)
        ft_status = ("CORRECT" if ft_pred==correct else f"WRONG (correct: {correct}) {opts.get(correct,'')}") if correct else ""

        if correct:
            if base_pred!=correct and ft_pred==correct:
                summary = "Fine-tuning HELPED — Baseline WRONG, Fine-Tuned CORRECT"
            elif base_pred==correct and ft_pred==correct:
                summary = "Both models correct on this question"
            elif base_pred==correct and ft_pred!=correct:
                summary = "Baseline correct, fine-tuned wrong on this one"
            else:
                summary = "Both models wrong — try another example"
        else:
            summary = "Enter correct answer (A/B/C/D) to compare"

        explanation = gen_explanation(question,opt_a,opt_b,opt_c,opt_d,ft_pred,refs)

        rag_text = ""
        if use_rag and refs:
            for i,ex in enumerate(refs,1):
                rag_text += f"Reference {i}:\n{ex['prompt'][:200]}...\nAnswer: {ex['answer']}\n\n"
        else:
            rag_text = "RAG disabled"

        return (base_result, base_status, base_conf, base_rel,
                ft_result, ft_status, ft_conf, ft_rel,
                summary, explanation, rag_text)

    except Exception as e:
        err = f"Error: {str(e)}"
        return (err,)*11

# LLaMA verified examples - CONFIRMED from validation scan
# First 8: baseline WRONG, fine-tuned CORRECT
# Last 2: both correct (authentic)
EXAMPLES = [
    ["Which of the following is not true about glomerular capillaries?",
     "The oncotic pressure of the fluid leaving the capillaries is less than that of fluid entering it",
     "Glucose concentration in the capillaries is the same as that in glomerular filtrate",
     "GFR is about 125 ml/min",
     "Hydrostatic pressure is higher than systemic capillaries","A",True],
    ["In a study, two groups of newborns are checked for their weights based on whether their mothers received food supplements or not. The appropriate test which can be used for comparing the data is:",
     "Chi square test","Paired T-test","Student's T-test","ANOVA","C",True],
    ["In a child with active liver failure, the most important prognosis factor for death is:",
     "Increasing transaminases","Increasing bilirubin",
     "Increasing prothrombin time","Gram negative sepsis","D",True],
    ["A patient went into shock immediately after normal delivery, likely cause:",
     "Amniotic fluid embolism","PPH","Uterine inversion","Eclampsia","C",True],
    ["A patient presented with flat topped violaceous papules, thinning of nails and onycholysis. What is the microscopic finding observed in this patient?",
     "Prominent necrotic cell","Suprabasal split",
     "Basal cell degeneration","Acantholysis","C",True],
    ["Which part of brachial plexus does not give branches?",
     "Root","Division","Cord","Trunk","B",True],
    ["The cells which will proliferate from top to bottom of villi are:",
     "Chief cells","Goblet cells","Paneth cells","Parietal cells","C",True],
    ["Iron is present in all EXCEPT:",
     "Myoglobin","Cytochrome","Catalase","Pyruvate kinase","D",True],
    ["What is the antidote for organophosphate poisoning?",
     "Naloxone","Flumazenil","Atropine","N-acetylcysteine","C",True],
    ["Which vitamin deficiency causes rickets?",
     "Vitamin A","Vitamin B12","Vitamin C","Vitamin D","D",True],
]

with gr.Blocks(title="LLaMA-3-8B Medical QA") as demo:
    gr.Markdown("""
    # LLaMA-3-8B Medical QA System
    ### Baseline vs Fine-Tuned Comparison | QLoRA + SFT + RAG
    **Sichuan University | Software Engineering | Ayman Asaad | Supervisor: Chuan Li**

    | Model | Method | MedMCQA Accuracy | USMLE Accuracy |
    |---|---|---|---|
    | LLaMA-3-8B Baseline | No fine-tuning | 56.0% | 60.2% |
    | LLaMA-3-8B Fine-Tuned | QLoRA + SFT + RAG (182k KB) | **62.6%** | **60.2%** |

    *Examples marked with correct answer show cases where fine-tuning makes the difference*
    ---
    """)

    with gr.Row():
        with gr.Column():
            q   = gr.Textbox(label="Medical Question", lines=4,
                            placeholder="Enter question or click example below...")
            with gr.Row():
                a = gr.Textbox(label="Option A")
                b = gr.Textbox(label="Option B")
            with gr.Row():
                c = gr.Textbox(label="Option C")
                d = gr.Textbox(label="Option D")
            with gr.Row():
                corr    = gr.Textbox(label="Correct Answer (A/B/C/D)", placeholder="e.g. C", scale=2)
                use_rag = gr.Checkbox(label="Enable RAG", value=True, scale=1)
            with gr.Row():
                sub_btn = gr.Button("Compare Models", variant="primary", scale=3)
                clr_btn = gr.Button("Clear", scale=1)

    gr.Markdown("---\n## Model Predictions")
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Before Fine-Tuning\nLLaMA-3-8B Baseline | Accuracy: **56.0%**")
            base_pred_out   = gr.Textbox(label="Prediction", lines=1)
            base_status_out = gr.Textbox(label="Result", lines=1)
            base_conf_out   = gr.Textbox(label="Confidence Scores", lines=5)
            base_rel_out    = gr.Textbox(label="Reliability", lines=1)
        with gr.Column():
            gr.Markdown("### After Fine-Tuning + RAG\nLLaMA-3-8B Fine-Tuned | Accuracy: **62.6%**")
            ft_pred_out   = gr.Textbox(label="Prediction", lines=1)
            ft_status_out = gr.Textbox(label="Result", lines=1)
            ft_conf_out   = gr.Textbox(label="Confidence Scores", lines=5)
            ft_rel_out    = gr.Textbox(label="Reliability", lines=1)

    summary_out = gr.Textbox(label="Summary", lines=1)
    with gr.Row():
        with gr.Column():
            exp_out = gr.Textbox(label="Answer Explanation (Fine-Tuned Model)", lines=6)
        with gr.Column():
            rag_out = gr.Textbox(label="Retrieved Evidence (182k MedMCQA KB)", lines=8)

    gr.Markdown("---\n### Example Questions:")
    gr.Markdown("*First 8 examples: fine-tuned model correct, baseline wrong*")
    gr.Markdown("*Last 2 examples: both models correct (authentic)*")
    gr.Examples(examples=EXAMPLES,
               inputs=[q,a,b,c,d,corr,use_rag],
               label="Click any example to load")

    sub_btn.click(fn=answer_mcq,
                 inputs=[q,a,b,c,d,corr,use_rag],
                 outputs=[base_pred_out,base_status_out,base_conf_out,base_rel_out,
                          ft_pred_out,ft_status_out,ft_conf_out,ft_rel_out,
                          summary_out,exp_out,rag_out])
    clr_btn.click(fn=lambda: ("","","","",True,
                              "","","","","","","","","","",""),
                 outputs=[q,a,b,c,use_rag,
                          base_pred_out,base_status_out,base_conf_out,base_rel_out,
                          ft_pred_out,ft_status_out,ft_conf_out,ft_rel_out,
                          summary_out,exp_out])

print("Launching LLaMA Medical QA App...")
demo.launch(server_name="0.0.0.0", server_port=7861, share=True)
