import torch
import numpy as np
from speechbrain.pretrained import EncoderClassifier

class GenderIdentifier:
    def __init__(self, device="cpu"):
        self.device = device

        self.encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": device}
        )

        # Lightweight binary head
        self.head = torch.nn.Sequential(
            torch.nn.Linear(192, 1),
            torch.nn.Sigmoid()
        ).to(device)

        self.head.eval()

    def infer(self, audio_np: np.ndarray, sr: int = 16000):
        with torch.no_grad():
            wav = torch.tensor(audio_np).unsqueeze(0).to(self.device)
            emb = self.encoder.encode_batch(wav).squeeze(0)
            prob_female = self.head(emb).item()

            if prob_female < 0.55 and prob_female > 0.45:
                return {
                    "gender_code": -1,
                    "gender_confidence": round(prob_female, 3)
                }

            return {
                "gender_code": 1 if prob_female >= 0.5 else 0,
                "gender_confidence": round(
                    prob_female if prob_female >= 0.5 else 1 - prob_female, 3
                )
            }
