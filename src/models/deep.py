import os
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.models.base_model import BaseModel


class _TokenDataset(Dataset):
    def __init__(self, input_ids, attention_masks, labels=None):
        self.input_ids = input_ids
        self.attention_masks = attention_masks
        self.labels = labels

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_masks[idx],
        }
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


class BERTClassifier(BaseModel):
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        max_len: int = 512,
        head_len: int = 128,
        name: str = "bert",
        settings: dict | None = None,
    ):
        super().__init__(name, settings=settings)

        self.max_len = max_len
        self.head_len = head_len
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        ).to(self.device)

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path: str, name="bert_loaded", settings: dict | None = None):
        return cls(model_name=path, name=name, settings=settings)


    def _encode(self, texts) -> tuple[list[list[int]], list[list[int]]]:
        """Head+tail truncation: [CLS] + first head_len + last tail_len + [SEP]."""
        raw_ids = self.tokenizer(
            list(texts),
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )["input_ids"]

        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        max_tokens = self.max_len - 2
        tail_len = max_tokens - self.head_len

        input_ids, attention_masks = [], []
        for ids in raw_ids:
            if len(ids) > max_tokens:
                ids = ids[: self.head_len] + ids[-tail_len:]
            seq = [cls_id] + ids + [sep_id]
            input_ids.append(seq)
            attention_masks.append([1] * len(seq))

        return input_ids, attention_masks


    def _make_loader(self, input_ids, attention_masks, labels=None, batch_size=8, shuffle=False):
        pad_id = self.tokenizer.pad_token_id

        def collate_fn(batch):
            max_l = max(len(x["input_ids"]) for x in batch)
            ids = [x["input_ids"] + [pad_id] * (max_l - len(x["input_ids"])) for x in batch]
            masks = [x["attention_mask"] + [0] * (max_l - len(x["attention_mask"])) for x in batch]
            out = {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }
            if "labels" in batch[0]:
                out["labels"] = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
            return out

        ds = _TokenDataset(input_ids, attention_masks, labels)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)

    def freeze_backbone(self, num_layers_to_freeze: int = 4):
        for layer in self.model.base_model.transformer.layer[:num_layers_to_freeze]:
            for param in layer.parameters():
                param.requires_grad = False

    def train(
        self,
        X_text,
        y,
        epochs: int = 3,
        batch_size: int = 8,
        gradient_accumulation_steps: int = 2,
        validation_split: float = 0.1,
        lr: float = 2e-5,
        patience: int = 2,
        warmup_ratio: float = 0.1,
    ):
        seed = (self.settings or {}).get("seed", 42)
        X_train, X_val, y_train, y_val = train_test_split(
            np.array(X_text),
            np.array(y),
            test_size=validation_split,
            stratify=y,
            random_state=seed,
        )

        tr_ids, tr_mask = self._encode(X_train)
        va_ids, va_mask = self._encode(X_val)

        train_loader = self._make_loader(tr_ids, tr_mask, y_train, batch_size=batch_size, shuffle=True)
        val_loader = self._make_loader(va_ids, va_mask, y_val, batch_size=batch_size * 2, shuffle=False)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        steps_per_epoch = (len(train_loader) + gradient_accumulation_steps - 1) // gradient_accumulation_steps
        total_steps = steps_per_epoch * epochs
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_acc = -1.0
        best_state = None
        no_improve = 0

        for epoch in range(1, epochs + 1):
            # --- Train ---
            self.model.train()
            train_loss = 0.0
            optimizer.zero_grad()

            for step, batch in enumerate(train_loader):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = self.model(**batch)
                    loss = out.loss
                    scaled_loss = loss / gradient_accumulation_steps

                scaler.scale(scaled_loss).backward()
                train_loss += loss.item() * len(batch["labels"])

                if (step + 1) % gradient_accumulation_steps == 0 or (step + 1) == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()

            train_loss /= len(y_train)

            # --- Validation ---
            self.model.eval()
            val_loss, correct = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = {k: v.to(self.device) for k, v in batch.items()}
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        out = self.model(**batch)
                    val_loss += out.loss.item() * len(batch["labels"])
                    preds = out.logits.argmax(dim=1)
                    correct += (preds == batch["labels"]).sum().item()
            val_loss /= len(y_val)
            val_acc = correct / len(y_val)

            print(f"Epoch {epoch}/{epochs} - loss: {train_loss:.4f} - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stopping at epoch {epoch}.")
                    break

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})


    def predict_proba(self, X_text, batch_size: int = 32):
        ids, _ = self._encode(X_text)
        n = len(ids)
        if n == 0:
            return np.empty(0, dtype=np.float32)

        # Sort descending: minimal padding + peak VRAM allocated on batch 0
        order = sorted(range(n), key=lambda i: len(ids[i]), reverse=True)
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else 0
        )

        self.model.eval()
        use_amp = self.device.type == "cuda"
        probs_sorted = torch.empty(n, dtype=torch.float32, device=self.device)

        with torch.inference_mode():
            for start in range(0, n, batch_size):
                batch_idx = order[start : start + batch_size]
                bs = len(batch_idx)
                max_l = len(ids[batch_idx[0]])

                batch_ids = [
                    ids[i] + [pad_id] * (max_l - len(ids[i])) for i in batch_idx
                ]
                batch_masks = [
                    [1] * len(ids[i]) + [0] * (max_l - len(ids[i]))
                    for i in batch_idx
                ]

                input_ids_t = torch.tensor(
                    batch_ids, dtype=torch.long, device=self.device
                )
                mask_t = torch.tensor(
                    batch_masks, dtype=torch.long, device=self.device
                )

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = self.model(
                        input_ids=input_ids_t, attention_mask=mask_t
                    ).logits
                probs_sorted[start : start + bs] = torch.softmax(
                    logits.float(), dim=1
                )[:, 1]

        probs_out = np.empty(n, dtype=np.float32)
        probs_out[order] = probs_sorted.cpu().numpy()
        return probs_out