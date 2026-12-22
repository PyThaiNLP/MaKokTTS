"""Multi-speaker Qwen3-TTS 12Hz dataset for SFT with inline emotion tags.

Builds non-streaming Qwen3-TTS prompt sequences (all text tokens first, followed by
`codec_bos_id` and 12 Hz RVQ audio codes) and pads/crops `ref_mel` to a fixed frame
length so batches can mix multiple speakers with varying reference clip durations.
"""

from __future__ import annotations

from typing import Any, List, Tuple, Union

import librosa
import numpy as np
import torch
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram
from torch.utils.data import Dataset

AudioLike = Union[str, np.ndarray, Tuple[np.ndarray, int]]


class MultiSpeakerTTSDataset(Dataset):
    """Qwen3-TTS 12Hz SFT dataset supporting multi-speaker variable-length reference audio."""

    def __init__(
        self,
        data_list: List[dict],
        processor: Any,
        config: Qwen3TTSConfig,
        ref_mel_frames: int = 360,
    ):
        self.data_list = data_list
        self.processor = processor
        self.config = config
        self.ref_mel_frames = ref_mel_frames

    def __len__(self) -> int:
        return len(self.data_list)

    @staticmethod
    def _load_audio_to_np(path: str) -> Tuple[np.ndarray, int]:
        audio, sr = librosa.load(path, sr=None, mono=True)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1)
        return audio.astype(np.float32), int(sr)

    @staticmethod
    def _build_assistant_text(text: str) -> str:
        return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"

    def _tokenize_text(self, text: str) -> torch.Tensor:
        out = self.processor(text=text, return_tensors="pt", padding=True)
        input_id = out["input_ids"]
        return input_id.unsqueeze(0) if input_id.dim() == 1 else input_id

    @torch.inference_mode()
    def _extract_mels(self, audio: np.ndarray, sr: int) -> torch.Tensor:
        if sr != 24000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=24000).astype(np.float32)
        mels = mel_spectrogram(
            torch.from_numpy(audio).unsqueeze(0),
            n_fft=1024,
            num_mels=128,
            sampling_rate=24000,
            hop_size=256,
            win_size=1024,
            fmin=0,
            fmax=12000,
        ).transpose(1, 2)
        return mels

    def __getitem__(self, idx: int) -> dict:
        item = self.data_list[idx]
        text_ids = self._tokenize_text(self._build_assistant_text(item["text"]))
        audio_codes = torch.tensor(item["audio_codes"], dtype=torch.long)

        ref_path = item["ref_audio"]
        if isinstance(ref_path, list):
            ref_path = ref_path[0]
        wav, sr = self._load_audio_to_np(ref_path)
        ref_mel = self._extract_mels(wav, sr)  # [1, T_ref, 128]

        t = ref_mel.shape[1]
        if t >= self.ref_mel_frames:
            ref_mel = ref_mel[:, : self.ref_mel_frames, :]
        else:
            pad = torch.zeros((1, self.ref_mel_frames - t, ref_mel.shape[2]), dtype=ref_mel.dtype)
            ref_mel = torch.cat([ref_mel, pad], dim=1)

        return {
            "text_ids": text_ids[:, :-5],  # [1, L_txt]
            "audio_codes": audio_codes,    # [L_aud, 16]
            "ref_mel": ref_mel,            # [1, ref_mel_frames, 128]
        }

    def collate_fn(self, batch: List[dict]) -> dict:
        item_lengths = [b["text_ids"].shape[1] + b["audio_codes"].shape[0] for b in batch]
        max_length = max(item_lengths) + 8
        bsz, seq_len = len(batch), max_length

        input_ids = torch.zeros((bsz, seq_len, 2), dtype=torch.long)
        codec_ids = torch.zeros((bsz, seq_len, 16), dtype=torch.long)
        text_embedding_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
        codec_embedding_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
        codec_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
        attention_mask = torch.zeros((bsz, seq_len), dtype=torch.long)
        codec_0_labels = torch.full((bsz, seq_len), -100, dtype=torch.long)

        tc = self.config.talker_config

        for i, data in enumerate(batch):
            text_ids = data["text_ids"]
            audio_codes = data["audio_codes"]
            audio_codec_0 = audio_codes[:, 0]

            t_len = text_ids.shape[1]
            c_len = audio_codec_0.shape[0]

            # Text channel (non-streaming layout)
            input_ids[i, :3, 0] = text_ids[0, :3]
            input_ids[i, 3:7, 0] = self.config.tts_pad_token_id
            input_ids[i, 7, 0] = self.config.tts_bos_token_id
            input_ids[i, 8 : 8 + t_len - 3, 0] = text_ids[0, 3:]
            input_ids[i, 8 + t_len - 3, 0] = self.config.tts_eos_token_id
            input_ids[i, 8 + t_len - 2 : 8 + t_len + c_len, 0] = self.config.tts_pad_token_id
            text_embedding_mask[i, : 8 + t_len + c_len] = True

            # Codec channel
            input_ids[i, 3:8, 1] = torch.tensor(
                [
                    tc.codec_nothink_id,
                    tc.codec_think_bos_id,
                    tc.codec_think_eos_id,
                    0,  # placeholder for speaker_encoder embedding
                    tc.codec_pad_id,
                ],
                dtype=torch.long,
            )
            input_ids[i, 8 : 8 + t_len - 2, 1] = tc.codec_pad_id
            input_ids[i, 8 + t_len - 2, 1] = tc.codec_bos_id
            input_ids[i, 8 + t_len - 1 : 8 + t_len - 1 + c_len, 1] = audio_codec_0
            input_ids[i, 8 + t_len - 1 + c_len, 1] = tc.codec_eos_token_id

            codec_0_labels[i, 8 + t_len - 1 : 8 + t_len - 1 + c_len] = audio_codec_0
            codec_0_labels[i, 8 + t_len - 1 + c_len] = tc.codec_eos_token_id
            codec_ids[i, 8 + t_len - 1 : 8 + t_len - 1 + c_len, :] = audio_codes

            codec_embedding_mask[i, 3 : 8 + t_len + c_len] = True
            codec_embedding_mask[i, 6] = False  # speaker_encoder embedding injected here

            codec_mask[i, 8 + t_len - 1 : 8 + t_len - 1 + c_len] = True
            attention_mask[i, : 8 + t_len + c_len] = 1

        ref_mels = torch.cat([d["ref_mel"] for d in batch], dim=0)

        return {
            "input_ids": input_ids,
            "ref_mels": ref_mels,
            "attention_mask": attention_mask,
            "text_embedding_mask": text_embedding_mask.unsqueeze(-1),
            "codec_embedding_mask": codec_embedding_mask.unsqueeze(-1),
            "codec_0_labels": codec_0_labels,
            "codec_ids": codec_ids,
            "codec_mask": codec_mask,
        }
