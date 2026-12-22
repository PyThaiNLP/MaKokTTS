# MaKokTTS (มะกอก TTS) v1

Open-source **Thai Text-to-Speech (TTS)** with **inline mid-sentence emotion control** and **true zero-shot voice cloning**, built by fine-tuning [`Qwen/Qwen3-TTS-12Hz-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) (**Apache 2.0**) on a verified multi-actor emotional Thai studio dataset.

- **Pre-trained Model (PyTorch + ONNX):** [`pythainlp/MaKokTTS-v1`](https://huggingface.co/pythainlp/MaKokTTS-v1)
- **Dataset (76.19h, 43,331 clips):** [`pythainlp/MaKokTTS-v1-dataset`](https://huggingface.co/datasets/pythainlp/MaKokTTS-v1-dataset)

Example prompt:
```text
[neutral]ผมมีข่าวร้าย [sad]คุณยายจากเราไปแล้ว
```

### Supported Inline Emotion Tags (9)
`[neutral]` · `[happy]` · `[sad]` · `[angry]` · `[fear]` · `[surprise]` · `[calm]` · `[whisper]` · `[loud]`

You can switch emotions **mid-sentence** as many times as you want, while cloning **any unseen speaker** from a 3–10 second reference WAV.

---

## Repository Structure

```text
qwen3-thai-em/
├── qwen3_thai_em/
│   ├── tags.py                 # Inline emotion tag parser
│   ├── corpus_taxonomy.py      # 9 emotions x 20 Thai domains x 6 registers + Thai cleaner
│   ├── teacher_omnivoice.py    # OmniVoice + THAI-SER multi-emotion teacher
│   ├── data_pipeline.py        # Verified studio audio generator (ECAPA + Whisper CER gates)
│   └── dataset.py              # MultiSpeakerTTSDataset (fixed ref_mel + Qwen3-TTS layout)
├── scripts/
│   ├── 01_generate_prompts.py     # Step 1: Generate emotional Thai prompts (Qwen3-4B-Instruct)
│   ├── 02_validate_prompts.py     # Step 2: Deduplicate, clean, and split train/val/test
│   ├── 03_build_refbank.py        # Step 3: Curate THAI-SER studio emotion reference bank
│   ├── 04_generate_dataset.py     # Step 4A: Multi-GPU verified emotional Thai audio generation
│   ├── 04b_download_hf_dataset.py # Step 4B: (Shortcut) Download ready dataset from HuggingFace Hub
│   ├── 05_extract_codes.py        # Step 5: Multi-GPU 12 Hz Qwen3-TTS audio code extraction
│   ├── 06_train.py                # Step 6: Multi-GPU bf16 DDP SFT (with exact alignment fixes)
│   ├── 07_eval.py                 # Step 7: Thai Whisper CER + ECAPA-TDNN speaker similarity
│   ├── 08_build_hf_dataset.py     # Step 8: Package dataset into HuggingFace Parquet shards
│   ├── export_onnx.py             # Export all 6 sub-models to ONNX + verify vs PyTorch
│   ├── optimize_onnx.py           # Optional INT8/FP16 ONNX optimization
│   ├── infer.py                   # PyTorch zero-shot voice cloning + inline emotion CLI
│   ├── infer_onnx.py              # Pure ONNX Runtime CLI (no PyTorch required)
│   └── run_train.sh               # Convenience multi-GPU training launcher
├── requirements-data.txt
├── requirements-train.txt
├── requirements-onnx.txt
└── LICENSE                        # Apache 2.0
```

---

## Quickstart: Installation

We recommend two lightweight virtual environments (or one venv pinned to `transformers==4.57.3` for Qwen3-TTS):

```bash
# 1. Training & Inference environment (Qwen3-TTS requires transformers==4.57.3)
python3 -m venv .venv-train
source .venv-train/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-train.txt
pip install git+https://github.com/QwenLM/Qwen3-TTS.git

# 2. (Optional, only if regenerating the dataset from scratch) Data & Eval environment
python3 -m venv .venv-data
source .venv-data/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-data.txt
```

---

## Full End-to-End Replication Pipeline

### Step 1 — Generate the Emotional Thai Prompt Corpus (12k+ prompts)
Uses `Qwen/Qwen3-4B-Instruct-2507` across GPUs to generate balanced single-emotion, 2-emotion switch (all 72 ordered pairs), and 3-emotion storytelling Thai prompts:
```bash
python3 scripts/01_generate_prompts.py \
  --out-dir data/corpus_v1/raw_shards \
  --gpus 0,1
```

### Step 2 — Clean, Deduplicate, and Split Prompts
```bash
python3 scripts/02_validate_prompts.py \
  --raw-dir data/corpus_v1/raw_shards \
  --out-dir data/corpus_v1
```
Produces `train_prompts.jsonl`, `val_prompts.jsonl`, `test_prompts.jsonl`, `eval_showcase.jsonl`, and `corpus_stats.json`.

### Step 3 — Build Curated Studio THAI-SER Reference Bank
Selects clean studio `mic_con` male and female actors from [`airesearch/thai-ser`](https://huggingface.co/datasets/airesearch/thai-ser) with high annotator agreement across all 5 core emotions (`Neutral`, `Happy`, `Sad`, `Angry`, `Frustrated`), resamples to 24 kHz, and transcribes with `biodatlab/whisper-small-th-combined`:
```bash
python3 scripts/03_build_refbank.py \
  --out-dir data/thaiser_refbank \
  --n-female 2 --n-male 2 \
  --device cuda:0
```

### Step 4 — Generate Verified Emotional Thai Studio Dataset (or Download from HuggingFace)

**Option A — Generate from scratch (~43k clips, 76h):**
Synthesizes studio utterances across GPUs using [`k2-fsa/OmniVoice`](https://huggingface.co/k2-fsa/OmniVoice) conditioned on the THAI-SER reference bank, with automatic **ECAPA-TDNN speaker similarity** and **Thai Whisper CER** quality gates:
```bash
python3 scripts/04_generate_dataset.py \
  --prompts data/corpus_v1/train_prompts.jsonl \
  --refbank data/thaiser_refbank/refbank.json \
  --output-dir outputs/dataset_v1 \
  --gpus 0,1
```

**Option B — Skip Steps 1–4 and download the published HuggingFace dataset:**
```bash
python3 scripts/03_build_refbank.py --out-dir data/thaiser_refbank --n-female 2 --n-male 2
python3 scripts/04b_download_hf_dataset.py \
  --hf-repo pythainlp/MaKokTTS-v1-dataset \
  --output-dir outputs/dataset_v1
```

*(To package your generated `outputs/dataset_v1/manifest.jsonl` into HuggingFace Hub Parquet shards with embedded 24 kHz FLAC audio, run `python3 scripts/08_build_hf_dataset.py --manifest outputs/dataset_v1/manifest.jsonl --out-dir qwen3-thai-em-dataset-hf`.)*

### Step 5 — Extract 12 Hz Qwen3-TTS Audio Codes
Switch to `.venv-train` (`transformers==4.57.3` + `qwen-tts`):
```bash
python3 scripts/05_extract_codes.py \
  --manifest outputs/dataset_v1/manifest.jsonl \
  --refbank data/thaiser_refbank/refbank.json \
  --out-dir data/qwen3_codes \
  --gpus 0,1
```

### Step 6 — Fine-Tune `Qwen3-TTS-12Hz-0.6B-Base` (Zero-Shot Preserved)
Trains across 2 GPUs (`bf16` DDP, `eff_bs=32`, `lr=5e-5`, cosine LR, 6 epochs, ~70 min on 2× RTX 4090) while keeping `speaker_encoder` frozen so zero-shot voice cloning stays intact:
```bash
chmod +x scripts/run_train.sh
./scripts/run_train.sh 2 data/qwen3_codes/train_with_codes.jsonl models/qwen3_thai_em path/to/unseen_ref.wav
```
*(In our experiments, `checkpoint-epoch-3` achieved the best balance: **`0.000` Thai CER** on all showcase prompts and **`0.446` ECAPA speaker similarity** on an unseen zero-shot voice.)*

### Step 7 — Run Inference (Zero-Shot Voice Cloning + Inline Emotions)
```bash
# X-vector zero-shot mode (only needs a 3-10s reference WAV)
python3 scripts/infer.py \
  --ckpt models/qwen3_thai_em/checkpoint-epoch-3 \
  --ref-audio path/to/any_voice.wav \
  --text "[neutral]ผมมีข่าวร้าย [sad]คุณยายจากเราไปแล้ว" \
  --out output.wav

# Full ICL zero-shot mode (also pass transcript of the reference WAV)
python3 scripts/infer.py \
  --ckpt models/qwen3_thai_em/checkpoint-epoch-3 \
  --ref-audio path/to/any_voice.wav \
  --ref-text "ข้อความที่พูดในไฟล์เสียงตัวอย่าง" \
  --text "[happy]ยินดีด้วยนะ [whisper]แต่อย่าเพิ่งบอกใครล่ะ" \
  --out output_icl.wav
```

### Step 8 — Evaluate Model Quality
```bash
python3 scripts/07_eval.py \
  --samples-dir models/qwen3_thai_em/samples_epoch_3 \
  --ref-audio path/to/unseen_ref.wav
```

### Step 9 — Export to ONNX & Run with ONNX Runtime (No PyTorch at Inference)
Export all 6 sub-models (`speaker_encoder.onnx`, `text_project.onnx`, `codec_embed.onnx`, `talker.onnx`, `code_predictor.onnx`, `speech_decoder.onnx`) and verify each against PyTorch:
```bash
python3 scripts/export_onnx.py \
  --ckpt models/qwen3_thai_em/checkpoint-epoch-3 \
  --out-dir models/qwen3_thai_em_onnx

# Optional: quantize to INT8 (faster CPU) or convert to FP16 (fast GPU + half size)
python3 scripts/optimize_onnx.py --src-dir models/qwen3_thai_em_onnx --out-dir models/qwen3_thai_em_onnx_int8 --mode int8
python3 scripts/optimize_onnx.py --src-dir models/qwen3_thai_em_onnx --out-dir models/qwen3_thai_em_onnx_fp16 --mode fp16
```

Run pure `onnxruntime` inference (works on CPU or CUDA via `onnxruntime-gpu`):
```bash
python3 scripts/infer_onnx.py \
  --onnx-dir models/qwen3_thai_em_onnx \
  --ref-audio path/to/any_voice.wav \
  --text "[neutral]ผมมีข่าวร้าย [sad]คุณยายจากเราไปแล้ว" \
  --out output_onnx.wav
```

---

## Key Technical Fixes in `scripts/06_train.py`

Replicating Qwen3-TTS Base fine-tuning cleanly requires fixing several subtle issues in upstream `sft_12hz.py`:
1. **Exact 1-step causal talker alignment**: `ForCausalLMLoss` already shifts `labels` left by 1 internally; passing `labels[:, 1:]` double-shifts targets by 2 frames. We pass the full unclipped sequence (`inputs_embeds`, `codec_0_labels`) so `codec_eos_token_id` is never dropped.
2. **Exact unshifted sub-talker cross-entropy**: Upstream `code_predictor.forward_finetune` calls `ForCausalLMLoss` on `sub_talker_logits` that are *already* aligned to `codec[:, 1:]`, shifting RVQ layers 1–15 off by +1. We compute exact unshifted `F.cross_entropy(sub_talker_logits, talker_codec_ids[:, 1:])`.
3. **0.6B-Base `text_projection`**: Projects `text_embedding` (`2048 -> 1024`) before summing with `codec_embedding`.
4. **DDP gradient synchronization**: Wraps forward pass inside `Qwen3EmoTrainWrapper` instead of calling unwrapped sub-modules.
5. **Preserved zero-shot cloning**: Freezes `speaker_encoder`, pads/crops variable-length `ref_mel` per speaker, saves `tts_model_type="base"`, and uses `non_streaming_mode=True` at inference to match the training layout.

## License
Apache 2.0 (see [LICENSE](LICENSE)).
