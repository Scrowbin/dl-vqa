"""The three VQA models of the original project.

Every model takes (image batch, list of question strings) and returns answer logits.
`pretrained=False` skips all weight downloads and is meant for tests and timing only.
"""
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50
from transformers import BertConfig, BertModel, BertTokenizer

MODEL_NAMES = ("baseline", "bert", "clip")
BERT_NAME = "bert-base-uncased"
# OpenAI's CLIP weights were trained with QuickGELU; plain "ViT-B-32" uses standard GELU.
CLIP_NAME, CLIP_WEIGHTS = "ViT-B-32-quickgelu", "openai"


def make_classifier(input_dim, hidden_dims, num_answers, dropout):
    layers = []
    for hidden in hidden_dims:
        layers += [nn.Linear(input_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout)]
        input_dim = hidden
    return nn.Sequential(*layers, nn.Linear(input_dim, num_answers))


def init_linear(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)


def make_resnet(pretrained):
    """ResNet50 without its classifier; only the last 50 parameter tensors are trained."""
    resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    resnet.fc = nn.Identity()
    for p in list(resnet.parameters())[:-50]:
        p.requires_grad = False
    return resnet


def imagenet_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class BaselineVQA(nn.Module):
    """ResNet50 + LSTM, concatenated and classified by an MLP."""

    def __init__(self, vocabulary, pretrained=True, embed_dim=300, hidden_dim=512, dropout=0.3):
        super().__init__()
        self.vocabulary = vocabulary
        self.img_encoder = make_resnet(pretrained)
        self.embedding = nn.Embedding(vocabulary.size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.bn_img, self.bn_text = nn.BatchNorm1d(2048), nn.BatchNorm1d(hidden_dim)
        self.classifier = make_classifier(2048 + hidden_dim, [512, 256],
                                          len(vocabulary.answers), dropout)
        init_linear(self.classifier)
        self.transform = imagenet_transform()

    def forward(self, images, questions):
        ids = torch.tensor([self.vocabulary.encode_question(q) for q in questions],
                           device=images.device)
        output, (hidden, _) = self.lstm(self.embedding(ids))
        text = self.bn_text(hidden[-1] + output.mean(dim=1))
        image = self.bn_img(self.img_encoder(images))
        return self.classifier(torch.cat([F.normalize(image, dim=1),
                                          F.normalize(text, dim=1)], dim=1))


class ResNetBERTVQA(nn.Module):
    """ResNet50 + BERT (first 6 layers frozen, mean pooling)."""

    def __init__(self, vocabulary, pretrained=True, freeze_layers=6, dropout=0.3):
        super().__init__()
        self.img_encoder = make_resnet(pretrained)
        if pretrained:
            self.tokenizer = BertTokenizer.from_pretrained(BERT_NAME)
            self.bert = BertModel.from_pretrained(BERT_NAME)
        else:
            self.tokenizer = None
            self.bert = BertModel(BertConfig())
        for layer in self.bert.encoder.layer[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
        self.bn_img, self.bn_text = nn.BatchNorm1d(2048), nn.BatchNorm1d(768)
        self.classifier = make_classifier(2048 + 768, [512], len(vocabulary.answers), dropout)
        init_linear(self.classifier)
        self.transform = imagenet_transform()

    def tokenize(self, questions):
        """BERT's own WordPiece ids. The original passed ids from the project's vocabulary."""
        if self.tokenizer is None:  # untrained test model: fixed-length dummy ids
            ids = torch.full((len(questions), 16), 1000)
            return ids, torch.ones_like(ids)
        encoded = self.tokenizer(list(questions), padding=True, truncation=True,
                                 max_length=32, return_tensors="pt")
        return encoded["input_ids"], encoded["attention_mask"]

    def forward(self, images, questions):
        ids, mask = (t.to(images.device) for t in self.tokenize(questions))
        hidden = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        weights = mask.unsqueeze(-1).float()
        text = self.bn_text((hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9))
        image = self.bn_img(self.img_encoder(images))
        return self.classifier(torch.cat([F.normalize(image, dim=1),
                                          F.normalize(text, dim=1)], dim=1))


class CLIPVQA(nn.Module):
    """Frozen CLIP ViT-B/32 with a trained gated fusion and classifier."""

    def __init__(self, vocabulary, pretrained=True, dropout=0.3):
        super().__init__()
        self.clip, _, self.transform = open_clip.create_model_and_transforms(
            CLIP_NAME, pretrained=CLIP_WEIGHTS if pretrained else None)
        self.tokenizer = open_clip.get_tokenizer(CLIP_NAME)
        for p in self.clip.parameters():
            p.requires_grad = False
        self.gate = nn.Sequential(nn.Linear(1024, 64), nn.ReLU(), nn.Linear(64, 2),
                                  nn.Softmax(dim=1))
        self.classifier = make_classifier(1536, [512, 256], len(vocabulary.answers), dropout)
        init_linear(self.gate)
        init_linear(self.classifier)

    @torch.no_grad()
    def encode(self, images, questions):
        """Frozen part. Its output never changes, so training can cache it."""
        tokens = self.tokenizer(list(questions)).to(images.device)
        return (F.normalize(self.clip.encode_image(images), dim=1),
                F.normalize(self.clip.encode_text(tokens), dim=1))

    def fuse(self, image, text):
        both = torch.cat([image, text], dim=1)
        gate = self.gate(both)
        weighted = gate[:, :1] * image + gate[:, 1:] * text
        return self.classifier(torch.cat([both, weighted], dim=1))

    def forward(self, images, questions):
        return self.fuse(*self.encode(images, questions))


def create_model(name, vocabulary, pretrained=True):
    classes = {"baseline": BaselineVQA, "bert": ResNetBERTVQA, "clip": CLIPVQA}
    if name not in classes:
        raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
    return classes[name](vocabulary, pretrained=pretrained)


def trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
