"""Multimodal transformer for sentiment (Final Assignment 3).

Encodes each modality with a pretrained transformer (BERT for text, ViT for face frames,
wav2vec2 for speech), projects them into a shared space and fuses them with a cross-modal
Transformer encoder (early/intermediate fusion), as opposed to the late fusion used at inference.

Dataset: MELD (utterance text + video frame + audio, labels: positive/negative/neutral).
Expected CSV columns: text, image_path, audio_path, sentiment

python -m training.train_multimodal --train data/meld/train.csv --val data/meld/dev.csv --epochs 5
"""

import argparse

import pandas as pd
import torch
import torchaudio
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, Wav2Vec2FeatureExtractor

LABELS = ["positive", "negative", "neutral"]
TEXT_ENC, IMAGE_ENC, AUDIO_ENC = "bert-base-uncased", "google/vit-base-patch16-224-in21k", "facebook/wav2vec2-base"


class MELDDataset(Dataset):
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)
        self.tok = AutoTokenizer.from_pretrained(TEXT_ENC)
        self.img_proc = AutoImageProcessor.from_pretrained(IMAGE_ENC)
        self.audio_proc = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_ENC)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        text = self.tok(row.text, truncation=True, max_length=64, padding="max_length", return_tensors="pt")
        image = self.img_proc(Image.open(row.image_path).convert("RGB"), return_tensors="pt")["pixel_values"][0]
        wav, sr = torchaudio.load(row.audio_path)
        wav = torchaudio.functional.resample(wav.mean(0), sr, 16_000)[: 16_000 * 6]
        audio = self.audio_proc(
            wav.numpy(),
            sampling_rate=16_000,
            max_length=16_000 * 6,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )["input_values"][0]
        return {
            "input_ids": text["input_ids"][0],
            "attention_mask": text["attention_mask"][0],
            "pixel_values": image,
            "audio": audio,
            "label": torch.tensor(LABELS.index(row.sentiment)),
        }


class MultimodalTransformer(nn.Module):
    def __init__(self, d_model: int = 256, n_layers: int = 2, freeze_encoders: bool = True):
        super().__init__()
        self.text_enc = AutoModel.from_pretrained(TEXT_ENC)
        self.image_enc = AutoModel.from_pretrained(IMAGE_ENC)
        self.audio_enc = AutoModel.from_pretrained(AUDIO_ENC)
        if freeze_encoders:
            for enc in (self.text_enc, self.image_enc, self.audio_enc):
                enc.requires_grad_(False)

        self.proj = nn.ModuleDict(
            {
                "text": nn.Linear(self.text_enc.config.hidden_size, d_model),
                "image": nn.Linear(self.image_enc.config.hidden_size, d_model),
                "audio": nn.Linear(self.audio_enc.config.hidden_size, d_model),
            }
        )
        self.modality_emb = nn.Embedding(3, d_model)  # tells the fusion layer which modality a token is from
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead=8, dim_feedforward=4 * d_model, batch_first=True, dropout=0.1)
        self.fusion = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.2), nn.Linear(d_model, len(LABELS)))

    def forward(self, input_ids, attention_mask, pixel_values, audio):
        t = self.proj["text"](self.text_enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
        v = self.proj["image"](self.image_enc(pixel_values=pixel_values).last_hidden_state)
        a = self.proj["audio"](self.audio_enc(audio).last_hidden_state)
        t, v, a = (x + self.modality_emb.weight[i] for i, x in enumerate((t, v, a)))

        b = t.size(0)
        tokens = torch.cat([self.cls.expand(b, -1, -1), t, v, a], dim=1)
        pad = torch.zeros(b, 1 + v.size(1) + a.size(1), dtype=torch.bool, device=t.device)
        mask = torch.cat([pad[:, :1], attention_mask == 0, pad[:, 1:]], dim=1)
        fused = self.fusion(tokens, src_key_padding_mask=mask)
        return self.head(fused[:, 0])


def run_epoch(model, loader, device, opt=None):
    train = opt is not None
    model.train(train)
    total_loss = correct = n = 0
    loss_fn = nn.CrossEntropyLoss()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("label")
        with torch.set_grad_enabled(train), torch.autocast(device_type=device, enabled=device == "cuda"):
            logits = model(**batch)
            loss = loss_fn(logits, labels)
        if train:
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        n += len(labels)
    return total_loss / n, correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dl = DataLoader(MELDDataset(args.train), batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_dl = DataLoader(MELDDataset(args.val), batch_size=args.batch_size, num_workers=2)

    model = MultimodalTransformer().to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    best = 0.0
    for epoch in range(args.epochs):
        tr_loss, tr_acc = run_epoch(model, train_dl, device, opt)
        va_loss, va_acc = run_epoch(model, val_dl, device)
        print(f"epoch {epoch + 1}: train loss {tr_loss:.4f} acc {tr_acc:.4f} | val loss {va_loss:.4f} acc {va_acc:.4f}")
        if va_acc > best:
            best = va_acc
            torch.save(model.state_dict(), "artifacts/multimodal_transformer.pt")


if __name__ == "__main__":
    main()
