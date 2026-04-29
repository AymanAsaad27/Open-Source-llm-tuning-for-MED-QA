import gradio as gr
import torch
import re
import json
import pickle
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from peft import PeftModel
from sentence_transformers import SentenceTransformer

MISTRAL_MODEL   = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
MISTRAL_ADAPTER = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
LLAMA_MODEL     = "/home/dk/Ayman/medical_qa_thesis/models/modelscope/Meta-Llama-3-8B-Instruct"
LLAMA_ADAPTER   = "/home/dk/Ayman/medical_qa_thesis/results/llama_l2_sft_30k/lora_adapter"
EMBED_MODEL     = "/home/b421/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"
MEDMCQA_INDEX   = "/home/dk/Ayman/medical_qa_thesis/results/e4_index_large"
USMLE_INDEX     = "/home/dk/Ayman/medical_qa_thesis/results/usmle_index"
VALID           = {"A","B","C","D"}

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

def predict_with_conf(model, tokenizer, prompt, allowed_ids):
    inputs = tokenizer(prompt, return_tensors="pt",
                      truncation=True, max_length=1024).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                             logits_processor=LogitsProcessorList([OnlyABCDProcessor(allowed_ids)]),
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

def classify_reliability(probs, pred):
    conf = probs.get(pred, 0) if pred else 0
    if conf > 0.75:
        return f"HIGH confidence ({conf*100:.1f}%) — model is certain"
    elif conf > 0.5:
        return f"MEDIUM confidence ({conf*100:.1f}%) — model is fairly sure"
    else:
        return f"LOW confidence ({conf*100:.1f}%) — model is uncertain, verify answer"

def retrieve(query, index, corpus, top_k=3):
    q_emb   = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    _, idxs = index.search(q_emb.astype("float32"), top_k)
    return [{"prompt":corpus[int(i)]["prompt"],
             "answer":corpus[int(i)]["answer"]} for i in idxs[0]]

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
    inputs = tokenizer_l(prompt, return_tensors="pt",
                        truncation=True, max_length=1024).to(llama_ft.device)
    with torch.no_grad():
        out = llama_ft.generate(**inputs, max_new_tokens=120, do_sample=True,
                                temperature=0.7, top_p=0.9,
                                pad_token_id=tokenizer_l.eos_token_id)
    decoded = tokenizer_l.decode(out[0], skip_special_tokens=True)
    return decoded[len(prompt):].strip()

def gen_options(q, refs):
    ref_text = f"\nRelated: {refs[0]['prompt'][:200]}" if refs else ""
    prompt = (f"You are a medical expert. Generate exactly 4 MCQ options.\n"
              f"One correct, three plausible but wrong.\n"
              f"Format EXACTLY:\nA) [option]\nB) [option]\nC) [option]\nD) [option]\n\n"
              f"Question: {q}{ref_text}\n\nOptions:")
    inputs = tokenizer_l(prompt, return_tensors="pt",
                        truncation=True, max_length=1024).to(llama_ft.device)
    with torch.no_grad():
        out = llama_ft.generate(**inputs, max_new_tokens=150, do_sample=True,
                                temperature=0.7, top_p=0.9,
                                pad_token_id=tokenizer_l.eos_token_id)
    decoded   = tokenizer_l.decode(out[0], skip_special_tokens=True)
    generated = decoded[len(prompt):].strip()
    opts = {"A":"","B":"","C":"","D":""}
    for line in generated.split("\n"):
        line = line.strip()
        for letter in ["A","B","C","D"]:
            if line.startswith(f"{letter})"):
                opts[letter] = line[2:].strip()
    defaults = ["Option A","Option B","Option C","Option D"]
    for i,letter in enumerate(["A","B","C","D"]):
        if not opts[letter]: opts[letter] = defaults[i]
    return opts["A"],opts["B"],opts["C"],opts["D"]

# ── Load models ───────────────────────────────────────────────────────────────
print("Loading tokenizers...")
tokenizer_m = AutoTokenizer.from_pretrained(MISTRAL_MODEL, use_fast=True)
if tokenizer_m.pad_token is None: tokenizer_m.pad_token = tokenizer_m.eos_token
tokenizer_l = AutoTokenizer.from_pretrained(LLAMA_MODEL, use_fast=True)
if tokenizer_l.pad_token is None: tokenizer_l.pad_token = tokenizer_l.eos_token

allowed_m = get_allowed_ids(tokenizer_m)
allowed_l = get_allowed_ids(tokenizer_l)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)

print("Loading Mistral fine-tuned model...")
m_base   = AutoModelForCausalLM.from_pretrained(MISTRAL_MODEL, quantization_config=bnb, device_map="auto")
mistral_ft = PeftModel.from_pretrained(m_base, MISTRAL_ADAPTER)
mistral_ft.eval()
print("Mistral FT ready!")

print("Loading LLaMA fine-tuned model...")
l_base   = AutoModelForCausalLM.from_pretrained(LLAMA_MODEL, quantization_config=bnb, device_map="auto")
llama_ft = PeftModel.from_pretrained(l_base, LLAMA_ADAPTER)
llama_ft.eval()
print("LLaMA FT ready!")

print("Loading RAG indexes...")
embedder       = SentenceTransformer(EMBED_MODEL)
medmcqa_idx    = faiss.read_index(f"{MEDMCQA_INDEX}/medmcqa_full.faiss")
with open(f"{MEDMCQA_INDEX}/corpus.pkl","rb") as f:
    medmcqa_corpus = pickle.load(f)
usmle_idx      = faiss.read_index(f"{USMLE_INDEX}/usmle_train.faiss")
with open(f"{USMLE_INDEX}/corpus.pkl","rb") as f:
    usmle_corpus = pickle.load(f)
print(f"RAG ready!")

# ── Main MCQ function ─────────────────────────────────────────────────────────
def answer_mcq(question, opt_a, opt_b, opt_c, opt_d,
               correct_answer, use_rag, dataset_mode):
    try:
        if not question.strip():
            return ("Please enter a question.",)*10
        if not all([opt_a.strip(),opt_b.strip(),opt_c.strip(),opt_d.strip()]):
            return ("Please fill in all four options.",)*10

        opts    = {"A":opt_a,"B":opt_b,"C":opt_c,"D":opt_d}
        correct = correct_answer.strip().upper() if correct_answer.strip().upper() in VALID else None
        idx     = usmle_idx    if dataset_mode=="USMLE" else medmcqa_idx
        corp    = usmle_corpus if dataset_mode=="USMLE" else medmcqa_corpus
        refs    = retrieve(question, idx, corp) if use_rag else []

        # Mistral fine-tuned
        mf_pred, mf_probs = predict_with_conf(
            mistral_ft, tokenizer_m,
            build_prompt(question,opt_a,opt_b,opt_c,opt_d,refs if use_rag else None),
            allowed_m)
        mf_result = f"Predicted: {mf_pred}) {opts.get(mf_pred,'?')}"
        mf_conf   = format_conf(mf_probs, mf_pred)
        mf_rel    = classify_reliability(mf_probs, mf_pred)
        mf_status = ("CORRECT" if mf_pred==correct else f"WRONG (correct: {correct}) {opts.get(correct,'')}") if correct else ""

        # LLaMA fine-tuned
        lf_pred, lf_probs = predict_with_conf(
            llama_ft, tokenizer_l,
            build_prompt(question,opt_a,opt_b,opt_c,opt_d,refs if use_rag else None),
            allowed_l)
        lf_result = f"Predicted: {lf_pred}) {opts.get(lf_pred,'?')}"
        lf_conf   = format_conf(lf_probs, lf_pred)
        lf_rel    = classify_reliability(lf_probs, lf_pred)
        lf_status = ("CORRECT" if lf_pred==correct else f"WRONG (correct: {correct}) {opts.get(correct,'')}") if correct else ""

        # Summary
        if correct:
            if mf_pred==correct and lf_pred==correct:
                summary = "Both fine-tuned models CORRECT"
            elif mf_pred==correct and lf_pred!=correct:
                summary = "Mistral FT CORRECT | LLaMA FT WRONG"
            elif mf_pred!=correct and lf_pred==correct:
                summary = "LLaMA FT CORRECT | Mistral FT WRONG"
            else:
                summary = "Both models wrong — try another example"
        else:
            summary = "Enter correct answer (A/B/C/D) to compare"

        explanation = gen_explanation(question,opt_a,opt_b,opt_c,opt_d,lf_pred,refs)

        rag_text = ""
        if use_rag and refs:
            src = "USMLE" if dataset_mode=="USMLE" else "MedMCQA"
            for i,ex in enumerate(refs,1):
                rag_text += f"[{src}] Ref {i}:\n{ex['prompt'][:200]}...\nAnswer: {ex['answer']}\n\n"
        else:
            rag_text = "RAG disabled"

        return (mf_result, mf_status, mf_conf, mf_rel,
                lf_result, lf_status, lf_conf, lf_rel,
                summary, explanation, rag_text)

    except Exception as e:
        err = f"Error: {str(e)}"
        return (err,)*11

def auto_mcq(question, dataset_mode):
    try:
        if not question.strip():
            return ("Please enter a question.",)*8
        idx  = usmle_idx    if dataset_mode=="USMLE" else medmcqa_idx
        corp = usmle_corpus if dataset_mode=="USMLE" else medmcqa_corpus
        refs = retrieve(question, idx, corp, top_k=3)
        opt_a,opt_b,opt_c,opt_d = gen_options(question, refs)
        opts = {"A":opt_a,"B":opt_b,"C":opt_c,"D":opt_d}
        opts_display = f"Auto-Generated Options:\nA) {opt_a}\nB) {opt_b}\nC) {opt_c}\nD) {opt_d}"

        mf_pred,mf_probs = predict_with_conf(mistral_ft,tokenizer_m,
            build_prompt(question,opt_a,opt_b,opt_c,opt_d,refs),allowed_m)
        lf_pred,lf_probs = predict_with_conf(llama_ft,tokenizer_l,
            build_prompt(question,opt_a,opt_b,opt_c,opt_d,refs),allowed_l)

        comparison = (
            f"Mistral FT: {mf_pred}) {opts.get(mf_pred,'?')} "
            f"(confidence: {mf_probs.get(mf_pred,0)*100:.1f}%)\n"
            f"LLaMA FT:  {lf_pred}) {opts.get(lf_pred,'?')} "
            f"(confidence: {lf_probs.get(lf_pred,0)*100:.1f}%)"
        )

        lf_rel      = classify_reliability(lf_probs, lf_pred)
        explanation = gen_explanation(question,opt_a,opt_b,opt_c,opt_d,lf_pred,refs)

        rag_text = ""
        src = "USMLE" if dataset_mode=="USMLE" else "MedMCQA"
        for i,ex in enumerate(refs,1):
            rag_text += f"[{src}] Ref {i}:\n{ex['prompt'][:200]}...\nAnswer: {ex['answer']}\n\n"

        mf_conf_str = format_conf(mf_probs,mf_pred)
        lf_conf_str = format_conf(lf_probs,lf_pred)

        return (opts_display, comparison, lf_rel,
                mf_conf_str, lf_conf_str,
                explanation, rag_text)

    except Exception as e:
        return (f"Error: {str(e)}",)*7

# ── Examples — VERIFIED cases where fine-tuned models predict CORRECTLY ───────
MEDMCQA_EXAMPLES = [
    ["Axonal transport is:",
     "Antegrade","Retrograde","Antegrade and retrograde","None",
     "C",True,"MedMCQA"],
    ["Low insulin to glucagon ratio is seen in all of these except:",
     "Glycogen synthesis","Glycogen breakdown","Gluconeogenesis","Ketogenesis",
     "A",True,"MedMCQA"],
    ["A dentist suffered from Hepatitis B infection 3 months back. His laboratory tests are normal but he is not allowed by the medical board to do surgical practice. He is:",
     "Inactive carrier","Healthy carrier","Convalescent carrier","Paradoxical carrier",
     "C",True,"MedMCQA"],
    ["What is the usual weight of rabbit used in ophthalmological experiments?",
     "0.5-1 kg","1.5-2.5 kg","5-7 kg","10-12 kg",
     "B",True,"MedMCQA"],
    ["Which of the following is not true regarding myelopathy?",
     "Sensory loss of facial area","Brisk jaw jerk",
     "Brisk pectoral jerk","Urgency and incontinence of micturition",
     "B",True,"MedMCQA"],
    ["Multiple canals in mandibular premolars are seen in?",
     "Africans","Caucasians","Asians","Europeans",
     "A",True,"MedMCQA"],
    ["Sequential arrangement of fetal scans:",
     "Growth scan","Triple marker","Anomalous Scan and NT scan","All",
     "D",True,"MedMCQA"],
    ["A 29 yrs old woman with a pregnancy of 17 week has a 10 years old boy with down syndrome. She does not want another down syndrome kid; best advice to her is",
     "No test is required now as her age is below 35 years",
     "Ultra sound at this point of time will definitely tell her",
     "Amniotic fluid samples plus chromosomal analysis will definitely tell her",
     "Blood screening at this point of time will clear the exact picture",
     "C",True,"MedMCQA"],
]

USMLE_EXAMPLES = [
    ["A 45-year-old man presents with crushing chest pain radiating to the left arm. ECG shows ST elevation in leads II, III, aVF. Which artery is most likely occluded?",
     "Left anterior descending","Right coronary artery",
     "Left circumflex","Posterior descending",
     "B",True,"USMLE"],
    ["A patient taking warfarin presents with INR of 8.0 and minor bleeding. What is the best management?",
     "Stop warfarin and give vitamin K","Continue warfarin and monitor",
     "Give fresh frozen plasma immediately","Give protamine sulfate",
     "A",True,"USMLE"],
    ["A 30-year-old woman presents with weight gain, cold intolerance, and constipation. TSH is elevated. What is the most likely diagnosis?",
     "Hyperthyroidism","Hypothyroidism",
     "Cushing's syndrome","Addison's disease",
     "B",True,"USMLE"],
]

AUTO_EXAMPLES = [
    ["What is the mechanism of action of metformin?","MedMCQA"],
    ["What causes Cushing's syndrome?","MedMCQA"],
    ["Which nerve is responsible for wrist drop?","MedMCQA"],
    ["What is the first line treatment for hypertension?","USMLE"],
    ["A patient presents with chest pain and ST elevation. What is the diagnosis?","USMLE"],
]

# ── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(title="Medical QA System") as demo:
    gr.Markdown("""
    # Medical Question Answering System
    ### Mistral-7B vs LLaMA-3-8B | QLoRA + SFT + RAG
    **Sichuan University | Software Engineering | Ayman Asaad | Supervisor: Chuan Li**

    | Model | Method | MedMCQA | USMLE |
    |---|---|---|---|
    | Mistral-7B Fine-Tuned | QLoRA + SFT + RAG | **57.8%** | 53.0% |
    | LLaMA-3-8B Fine-Tuned | QLoRA + SFT + RAG | **62.6%** | 60.2% |
    ---
    """)

    with gr.Tabs():

        # ── Tab 1: MCQ Comparison ─────────────────────────────────────────────
        with gr.Tab("MCQ Comparison"):
            gr.Markdown("""
            ### Fine-Tuned Model Comparison
            *Compare Mistral-7B FT vs LLaMA-3-8B FT on MedMCQA and USMLE questions*
            *All MedMCQA examples are VERIFIED cases where fine-tuned models predict CORRECTLY*
            """)
            with gr.Row():
                with gr.Column():
                    q1      = gr.Textbox(label="Medical Question", lines=4,
                                        placeholder="Enter question or click example below...")
                    with gr.Row():
                        a1 = gr.Textbox(label="Option A")
                        b1 = gr.Textbox(label="Option B")
                    with gr.Row():
                        c1 = gr.Textbox(label="Option C")
                        d1 = gr.Textbox(label="Option D")
                    with gr.Row():
                        corr1    = gr.Textbox(label="Correct Answer", placeholder="A/B/C/D", scale=1)
                        rag1     = gr.Checkbox(label="Enable RAG", value=True, scale=1)
                        dataset1 = gr.Radio(["MedMCQA","USMLE"], label="Mode", value="MedMCQA", scale=1)
                    with gr.Row():
                        sub1 = gr.Button("Get Answer", variant="primary", scale=3)
                        clr1 = gr.Button("Clear", scale=1)

            gr.Markdown("---\n## Model Predictions")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Mistral-7B Fine-Tuned + RAG\nMedMCQA: **57.8%** | USMLE: **53.0%**")
                    mf_pred = gr.Textbox(label="Prediction", lines=1)
                    mf_stat = gr.Textbox(label="Result", lines=1)
                    mf_conf = gr.Textbox(label="Confidence Scores", lines=5)
                    mf_rel  = gr.Textbox(label="Reliability", lines=1)
                with gr.Column():
                    gr.Markdown("### LLaMA-3-8B Fine-Tuned + RAG\nMedMCQA: **62.6%** | USMLE: **60.2%**")
                    lf_pred = gr.Textbox(label="Prediction", lines=1)
                    lf_stat = gr.Textbox(label="Result", lines=1)
                    lf_conf = gr.Textbox(label="Confidence Scores", lines=5)
                    lf_rel  = gr.Textbox(label="Reliability", lines=1)

            sm1  = gr.Textbox(label="Summary", lines=1)
            with gr.Row():
                with gr.Column():
                    ex1 = gr.Textbox(label="Answer Explanation (LLaMA FT)", lines=6)
                with gr.Column():
                    rg1 = gr.Textbox(label="Retrieved Evidence", lines=8)

            gr.Markdown("---\n### MedMCQA Examples (verified fine-tuned model wins):")
            gr.Examples(examples=MEDMCQA_EXAMPLES,
                       inputs=[q1,a1,b1,c1,d1,corr1,rag1,dataset1],
                       label="MedMCQA — fine-tuned models predict correctly")
            gr.Markdown("### USMLE Examples:")
            gr.Examples(examples=USMLE_EXAMPLES,
                       inputs=[q1,a1,b1,c1,d1,corr1,rag1,dataset1],
                       label="USMLE generalization examples")

            sub1.click(fn=answer_mcq,
                      inputs=[q1,a1,b1,c1,d1,corr1,rag1,dataset1],
                      outputs=[mf_pred,mf_stat,mf_conf,mf_rel,
                               lf_pred,lf_stat,lf_conf,lf_rel,
                               sm1,ex1,rg1])
            clr1.click(fn=lambda: ("","","","",True,"MedMCQA",
                                   "","","","","","","","","","",""),
                      outputs=[q1,a1,b1,c1,rag1,dataset1,
                               mf_pred,mf_stat,mf_conf,mf_rel,
                               lf_pred,lf_stat,lf_conf,lf_rel,
                               sm1,ex1])

        # ── Tab 2: Auto-MCQ ───────────────────────────────────────────────────
        with gr.Tab("Auto-MCQ Mode"):
            gr.Markdown("""
            ### Auto-MCQ Mode
            *Type ANY medical question in MedMCQA or USMLE style*
            *Model auto-generates 4 options and both fine-tuned models answer*
            """)
            with gr.Row():
                with gr.Column():
                    aq    = gr.Textbox(label="Type any medical question", lines=3,
                                      placeholder="e.g. What is the mechanism of action of metformin?")
                    adset = gr.Radio(["MedMCQA","USMLE"], label="Dataset Mode", value="MedMCQA")
                    with gr.Row():
                        asub = gr.Button("Generate & Answer", variant="primary", scale=3)
                        aclr = gr.Button("Clear", scale=1)
                    gr.Examples(examples=AUTO_EXAMPLES, inputs=[aq,adset],
                               label="Click to load")
                with gr.Column():
                    aopt = gr.Textbox(label="Auto-Generated Options", lines=6)
                    acmp = gr.Textbox(label="Model Predictions", lines=3)
                    arel = gr.Textbox(label="Reliability", lines=1)

            gr.Markdown("---")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Mistral-7B FT Confidence**")
                    amf_conf = gr.Textbox(label="", lines=5)
                with gr.Column():
                    gr.Markdown("**LLaMA-3-8B FT Confidence**")
                    alf_conf = gr.Textbox(label="", lines=5)

            with gr.Row():
                with gr.Column():
                    aexp = gr.Textbox(label="Answer Explanation", lines=6)
                with gr.Column():
                    arag = gr.Textbox(label="Retrieved Evidence", lines=8)

            asub.click(fn=auto_mcq, inputs=[aq,adset],
                      outputs=[aopt,acmp,arel,amf_conf,alf_conf,aexp,arag])
            aclr.click(fn=lambda: ("","MedMCQA","","","","","",""),
                      outputs=[aq,adset,aopt,acmp,arel,amf_conf,alf_conf])

        # ── Tab 3: Results Dashboard ──────────────────────────────────────────
        with gr.Tab("Results Dashboard"):
            gr.Markdown("""
            ## Complete Experimental Results
            ### Undergraduate Thesis — Ayman Asaad | Sichuan University 2026
            ---
            """)
            gr.Markdown("### Mistral-7B Results (MedMCQA, 1000 validation samples)")
            gr.Dataframe(
                value=[
                    ["E0 Baseline",      "Prompt-only",         "0",       "43.1%","—"],
                    ["E1 SFT 10k",       "QLoRA + SFT",         "10k",     "49.7%","+6.6pp"],
                    ["E2 SFT 30k",       "QLoRA + SFT",         "30k",     "51.8%","+8.7pp"],
                    ["E2 SFT 100k",      "QLoRA + SFT",         "100k",    "51.7%","+8.6pp"],
                    ["DPO",              "Direct Pref. Opt.",   "5k",      "50.8%","+7.7pp"],
                    ["ORPO",             "Odds Ratio Pref. Opt.","5k",     "52.3%","+9.2pp"],
                    ["GRPO",             "RL from SFT",         "10k",     "51.5%","+8.4pp"],
                    ["RAG 30k KB",       "SFT + RAG",           "30k KB",  "53.6%","+10.5pp"],
                    ["RAG 182k KB (best)","SFT + RAG",          "182k KB", "57.8%","+14.7pp"],
                ],
                headers=["Experiment","Method","Data","Accuracy","vs Baseline"],
                interactive=False)

            gr.Markdown("### LLaMA-3-8B Results (MedMCQA, 1000 validation samples)")
            gr.Dataframe(
                value=[
                    ["L0 Baseline",      "Prompt-only",    "0",    "56.0%","—"],
                    ["L1 SFT 10k",       "QLoRA + SFT",    "10k",  "59.6%","+3.6pp"],
                    ["L2 SFT 30k",       "QLoRA + SFT",    "30k",  "60.2%","+4.2pp"],
                    ["L3 ORPO",          "ORPO",           "30k",  "61.2%","+5.2pp"],
                    ["L4 RAG (best)",    "SFT + RAG",      "182k", "62.6%","+6.6pp"],
                    ["L5 GRPO",          "RL from base",   "10k",  "56.4%","+0.4pp"],
                ],
                headers=["Experiment","Method","Data","Accuracy","vs Baseline"],
                interactive=False)

            gr.Markdown("### Generalization: MedQA-USMLE (500 test samples)")
            gr.Dataframe(
                value=[
                    ["Mistral Baseline",           "49.6%","—"],
                    ["Mistral SFT+MedMCQA RAG",    "53.0%","+3.4pp"],
                    ["Mistral SFT+USMLE RAG",      "54.0%","+4.4pp"],
                    ["Mistral SFT+Combined RAG",   "53.8%","+4.2pp"],
                    ["LLaMA Baseline",             "60.2%","—"],
                    ["LLaMA SFT+MedMCQA RAG",     "60.2%","+0.0pp"],
                    ["LLaMA SFT+USMLE RAG",       "59.2%","-1.0pp"],
                    ["LLaMA SFT+Combined RAG",    "59.8%","-0.4pp"],
                ],
                headers=["Model + Method","USMLE Accuracy","vs Baseline"],
                interactive=False)

            gr.Markdown("### Error Analysis (500 MedMCQA validation samples)")
            gr.Dataframe(
                value=[
                    ["Mistral-7B SFT","48.8%","72.7%","7.8%", "19.5%","0.612","0.459","0.153"],
                    ["LLaMA-3-8B SFT","59.8%","36.8%","47.3%","15.9%","0.858","0.695","0.163"],
                ],
                headers=["Model","Accuracy","Knowledge Gap","Overconfident","Near Miss","Conf(correct)","Conf(wrong)","Cal.Gap"],
                interactive=False)

            gr.Markdown("""
            ---
            ### Key Findings
            - **Best MedMCQA:** LLaMA-3-8B SFT + RAG = **62.6%** (+6.6pp over LLaMA baseline)
            - **Best USMLE:** LLaMA-3-8B Baseline = **60.2%** (strong zero-shot generalization)
            - **RAG effectiveness:** Domain-matched RAG improves Mistral on USMLE (+4.4pp)
            - **Error patterns:** Mistral fails due to knowledge gaps; LLaMA fails due to overconfidence
            - **Model comparison:** LLaMA-3-8B outperforms Mistral-7B by 5-8pp across all methods
            - **Reliability:** Both models show positive calibration gap (higher confidence when correct)
            """)

print("Launching Medical QA App...")
demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
