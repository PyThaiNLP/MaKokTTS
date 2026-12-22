"""Hybrid Emotional Thai TTS Dataset Pipeline (OmniVoice + THAI-SER default, or ZONOS3-Mini).

Generates multi-speaker, multi-emotion Thai speech (single-emotion and native
mid-sentence emotion-switching utterances), then applies:
  Gate 1: Audio integrity & duration filter (> 1.0s, non-silent, finite)
  Gate 2: ECAPA-TDNN speaker similarity (ensures emotion doesn't drift speaker timbre)
  Gate 3: Thai Whisper CER filter (`biodatlab/whisper-small-th-combined`)

Supports:
  - Multi-GPU parallel synthesis (`--gpus 0,1`)
  - Automatic resume (skips `utt_id`s already written to `manifest.jsonl`)
  - Both `omnivoice` (recommended, using curated THAI-SER studio actors) and `zonos3` teachers
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

from .teacher_omnivoice import DEFAULT_REFBANK_PATH, OmniVoiceThaiSERTeacher

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("EmoDataPipeline")


@dataclass
class UtteranceRecord:
    utt_id: str
    speaker_id: str
    wav_path: str
    tagged_text: str
    plain_text: str
    emotions: List[str]
    spans: List[Dict]
    duration_sec: float
    sample_rate: int
    speaker_sim: Optional[float] = None
    cer: Optional[float] = None
    source: str = "omnivoice_thaiser"


class QualityGate:
    """ECAPA-TDNN speaker verification + direct Thai Whisper CER quality filter (no torchcodec)."""

    def __init__(
        self,
        use_ecapa: bool = True,
        use_whisper: bool = True,
        device: str = "cuda:0",
        whisper_model: str = "biodatlab/whisper-small-th-combined",
    ):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.ecapa = None
        self.asr_processor = None
        self.asr_model = None

        if use_ecapa:
            try:
                from speechbrain.inference.speaker import SpeakerRecognition

                self.ecapa = SpeakerRecognition.from_hparams(
                    source="speechbrain/spkrec-ecapa-voxceleb",
                    run_opts={"device": self.device},
                )
                logger.info(f"[{self.device}] Loaded ECAPA-TDNN speaker verifier.")
            except Exception as e:
                logger.warning(f"ECAPA-TDNN unavailable ({e}); skipping speaker gate.")

        if use_whisper:
            try:
                from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

                self.asr_processor = AutoProcessor.from_pretrained(whisper_model)
                dtype = torch.float16 if "cuda" in self.device else torch.float32
                self.asr_model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    whisper_model, dtype=dtype
                ).to(self.device)
                self.asr_model.eval()
                logger.info(f"[{self.device}] Loaded Whisper ASR verifier ({whisper_model}).")
            except Exception as e:
                logger.warning(f"Whisper ASR unavailable ({e}); skipping CER gate.")

    def speaker_similarity(self, wav_a: str, wav_b: str) -> Optional[float]:
        if self.ecapa is None:
            return None
        score, _ = self.ecapa.verify_files(wav_a, wav_b)
        return float(score.squeeze().item())

    @torch.inference_mode()
    def compute_cer(
        self,
        wav_path: str,
        reference_text: str,
        wav_array: Optional[np.ndarray] = None,
        sample_rate: int = 24000,
    ) -> Optional[float]:
        if self.asr_model is None or self.asr_processor is None:
            return None
        import jiwer
        import torchaudio

        if wav_array is None:
            wav_array, sample_rate = sf.read(wav_path, dtype="float32")
        if wav_array.ndim > 1:
            wav_array = wav_array.mean(axis=-1)
        if sample_rate != 16000:
            wav_16k = torchaudio.functional.resample(
                torch.from_numpy(wav_array.astype(np.float32)), sample_rate, 16000
            ).numpy()
        else:
            wav_16k = wav_array.astype(np.float32)

        inputs = self.asr_processor(
            wav_16k, sampling_rate=16000, return_tensors="pt"
        )
        input_features = inputs.input_features.to(
            device=self.device, dtype=self.asr_model.dtype
        )
        gen_ids = self.asr_model.generate(
            input_features, language="thai", task="transcribe"
        )
        pred = self.asr_processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        ref_clean = reference_text.replace(" ", "").strip()
        pred_clean = pred.replace(" ", "").strip()
        if not ref_clean:
            return 1.0
        return float(jiwer.cer(ref_clean, pred_clean))


def _load_existing_ids(manifest_path: Path) -> Set[str]:
    done: Set[str] = set()
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["utt_id"])
                except Exception:
                    pass
    return done


def _run_shard(
    gpu_id: int,
    teacher_type: str,
    prompts: List[Dict],
    output_dir: Path,
    manifest_path: Path,
    refbank_path: Path,
    speakers_map: Optional[Dict[str, str]],
    speaker_filter: Optional[List[str]],
    min_duration: float,
    min_speaker_sim: float,
    max_cer: float,
    use_quality_gates: bool,
    whisper_model: str,
    seed_base: int,
) -> Tuple[int, int]:
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    wav_dir = output_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    done_ids = _load_existing_ids(manifest_path)

    if teacher_type == "omnivoice":
        teacher = OmniVoiceThaiSERTeacher(refbank_path=refbank_path, device=device)
        all_spk_ids = speaker_filter or teacher.speaker_ids()
        ref_wav_lookup = {s: teacher.reference_wav_for_speaker(s) for s in all_spk_ids}
        source_label = "omnivoice_thaiser"
    elif teacher_type == "zonos3":
        from .teacher_zonos3 import Zonos3Teacher

        if not speakers_map:
            raise ValueError("--speakers JSON is required when --teacher zonos3")
        teacher = Zonos3Teacher(device=device)
        all_spk_ids = list(speakers_map.keys())
        spk_embs = {s: teacher.embed_speaker_file(p) for s, p in speakers_map.items()}
        ref_wav_lookup = dict(speakers_map)
        source_label = "zonos3_teacher"
    else:
        raise ValueError(f"Unknown teacher_type: {teacher_type}")

    gate = QualityGate(
        use_ecapa=use_quality_gates,
        use_whisper=use_quality_gates,
        device=device,
        whisper_model=whisper_model,
    )

    kept = 0
    total = 0
    mode = "a" if manifest_path.exists() else "w"
    with manifest_path.open(mode, encoding="utf-8") as mf:
        pbar = tqdm(prompts, desc=f"GPU {gpu_id} ({teacher_type})", position=gpu_id)
        for idx, item in enumerate(pbar):
            tagged_text = item["text"]
            pid = item.get("id", f"utt_{idx:06d}")
            target_speakers = item.get("speakers", all_spk_ids)

            for spk_id in target_speakers:
                if spk_id not in ref_wav_lookup:
                    continue
                utt_id = f"{spk_id}_{pid}"
                if utt_id in done_ids:
                    continue
                total += 1
                out_wav = wav_dir / f"{utt_id}.wav"

                try:
                    if teacher_type == "omnivoice":
                        wav, sr, plain, spans = teacher.synthesize(
                            tagged_text=tagged_text,
                            speaker_id=spk_id,
                            seed=seed_base + idx * 17 + total,
                        )
                    else:
                        wav, sr, plain, spans = teacher.synthesize(
                            tagged_text=tagged_text,
                            speaker_embedding=spk_embs[spk_id],
                            language="th",
                            seed=seed_base + idx * 17 + total,
                            target_sr=24000,
                        )
                except Exception as e:
                    logger.warning(f"[ERR synth] {utt_id}: {e}")
                    continue

                dur = len(wav) / float(sr)
                rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
                if dur < min_duration or rms < 1e-4 or not np.isfinite(wav).all():
                    continue

                sf.write(str(out_wav), wav, sr)

                sim = gate.speaker_similarity(ref_wav_lookup[spk_id], str(out_wav))
                if sim is not None and sim < min_speaker_sim:
                    out_wav.unlink(missing_ok=True)
                    continue

                cer = gate.compute_cer(str(out_wav), plain, wav_array=wav, sample_rate=sr)
                if cer is not None and cer > max_cer:
                    out_wav.unlink(missing_ok=True)
                    continue

                rec = UtteranceRecord(
                    utt_id=utt_id,
                    speaker_id=spk_id,
                    wav_path=str(out_wav),
                    tagged_text=tagged_text,
                    plain_text=plain,
                    emotions=sorted({s.emotion for s in spans}),
                    spans=[
                        {
                            "text": s.text,
                            "emotion": s.emotion,
                            "emotion_id": s.emotion_id,
                            "intensity": s.intensity,
                            "char_start": s.char_start,
                            "char_end": s.char_end,
                        }
                        for s in spans
                    ],
                    duration_sec=round(dur, 3),
                    sample_rate=sr,
                    speaker_sim=round(sim, 4) if sim is not None else None,
                    cer=round(cer, 4) if cer is not None else None,
                    source=source_label,
                )
                mf.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
                mf.flush()
                kept += 1
                pbar.set_postfix(kept=kept, sim=f"{sim:.2f}" if sim else "-", cer=f"{cer:.2f}" if cer is not None else "-")

    logger.info(f"[GPU {gpu_id}] Finished shard: kept {kept}/{total} -> {manifest_path}")
    return kept, total


def stitch_same_speaker_pair(
    wav_a: np.ndarray,
    wav_b: np.ndarray,
    sr: int = 24000,
    pause_ms_range: Tuple[int, int] = (150, 320),
    crossfade_ms: int = 15,
    rng: Optional[random.Random] = None,
) -> np.ndarray:
    """Stitch two same-speaker utterances with different emotions for mid-sentence training."""
    rng = rng or random.Random()
    pause_samples = int(sr * rng.randint(*pause_ms_range) / 1000.0)
    room_tone = np.random.normal(0.0, 1e-4, size=pause_samples).astype(np.float32)

    fade = min(int(sr * crossfade_ms / 1000.0), len(wav_a) // 4, len(wav_b) // 4)
    a = wav_a.astype(np.float32).copy()
    b = wav_b.astype(np.float32).copy()
    if fade > 0:
        a[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        b[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)

    return np.concatenate([a, room_tone, b], axis=0)


def main():
    parser = argparse.ArgumentParser(
        description="Generate emotional Thai TTS dataset using OmniVoice + THAI-SER (or ZONOS3-Mini)."
    )
    parser.add_argument("--prompts", type=Path, required=True, help="JSONL file of tagged Thai prompts.")
    parser.add_argument(
        "--teacher",
        type=str,
        default="omnivoice",
        choices=["omnivoice", "zonos3"],
        help="Teacher backend (default: omnivoice with THAI-SER studio reference bank).",
    )
    parser.add_argument(
        "--refbank",
        type=Path,
        default=DEFAULT_REFBANK_PATH,
        help="Path to THAI-SER refbank.json (used when --teacher omnivoice).",
    )
    parser.add_argument(
        "--speaker-ids",
        type=str,
        default=None,
        help="Optional comma-separated subset of refbank speaker IDs (e.g. 'thaiser_female_1,thaiser_male_1').",
    )
    parser.add_argument(
        "--speakers",
        type=str,
        default=None,
        help="JSON mapping of speaker_id -> ref_wav_path (used when --teacher zonos3).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs, e.g. '0,1'.")
    parser.add_argument("--min-duration", type=float, default=1.0)
    parser.add_argument("--min-speaker-sim", type=float, default=0.25)
    parser.add_argument("--max-cer", type=float, default=0.25)
    parser.add_argument("--whisper-model", type=str, default="biodatlab/whisper-small-th-combined")
    parser.add_argument("--no-gates", action="store_true", help="Skip ECAPA/Whisper quality gates.")
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompts = [
        json.loads(line)
        for line in args.prompts.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    speakers_map = json.loads(args.speakers) if args.speakers else None
    speaker_filter = (
        [s.strip() for s in args.speaker_ids.split(",") if s.strip()]
        if args.speaker_ids
        else None
    )
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    if len(gpu_ids) == 1:
        _run_shard(
            gpu_id=gpu_ids[0],
            teacher_type=args.teacher,
            prompts=prompts,
            output_dir=args.output_dir,
            manifest_path=args.output_dir / "manifest.jsonl",
            refbank_path=args.refbank,
            speakers_map=speakers_map,
            speaker_filter=speaker_filter,
            min_duration=args.min_duration,
            min_speaker_sim=args.min_speaker_sim,
            max_cer=args.max_cer,
            use_quality_gates=not args.no_gates,
            whisper_model=args.whisper_model,
            seed_base=args.seed,
        )
    else:
        ctx = mp.get_context("spawn")
        procs = []
        shard_manifests = []
        for rank, gid in enumerate(gpu_ids):
            shard_prompts = prompts[rank :: len(gpu_ids)]
            shard_manifest = args.output_dir / f"manifest_gpu{gid}.jsonl"
            shard_manifests.append(shard_manifest)
            p = ctx.Process(
                target=_run_shard,
                args=(
                    gid,
                    args.teacher,
                    shard_prompts,
                    args.output_dir,
                    shard_manifest,
                    args.refbank,
                    speakers_map,
                    speaker_filter,
                    args.min_duration,
                    args.min_speaker_sim,
                    args.max_cer,
                    not args.no_gates,
                    args.whisper_model,
                    args.seed + rank * 100000,
                ),
            )
            p.start()
            procs.append(p)

        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker exited with code {p.exitcode}")

        # Merge per-GPU manifests into manifest.jsonl
        merged = args.output_dir / "manifest.jsonl"
        seen: Set[str] = set()
        count = 0
        with merged.open("w", encoding="utf-8") as fout:
            for sm in shard_manifests:
                if not sm.exists():
                    continue
                for line in sm.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    uid = json.loads(line)["utt_id"]
                    if uid not in seen:
                        seen.add(uid)
                        fout.write(line + "\n")
                        count += 1
        logger.info(f"Merged {count} total utterances -> {merged}")


if __name__ == "__main__":
    main()
