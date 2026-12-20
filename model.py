
import torch
import torch.nn as nn
import timm
from transformers import AutoModel, AutoTokenizer
from database import init_db, save_prediction, get_predictions

# Model configuration
IMAGE_MODEL_NAME = "tf_efficientnetv2_s"
TEXT_MODEL_NAME = (
    "microsoft/"
    "BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
)

NUM_CLASSES = 4
FUSION_DIM = 256
NUM_HEADS = 4

LABEL_NAMES = [
    "Normal",
    "Cardiomegaly",
    "Atelectasis",
    "Pleural_Effusion",
]


class CrossAttentionBlock(nn.Module):
    def __init__(self, embed_dim=256, num_heads=4, dropout=0.1):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(embed_dim)

        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
        )

        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        attention_output, _ = self.attention(
            query=query,
            key=key,
            value=value,
        )

        x = self.norm1(
            query + self.dropout(attention_output)
        )

        ff_output = self.feed_forward(x)

        return self.norm2(
            x + self.dropout(ff_output)
        )


class MultimodalMedicalModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        # Image encoder
        self.image_encoder = timm.create_model(
            IMAGE_MODEL_NAME,
            pretrained=False,
            num_classes=0,
        )

        image_dim = self.image_encoder.num_features

        self.image_projection = nn.Sequential(
            nn.Linear(image_dim, FUSION_DIM),
            nn.LayerNorm(FUSION_DIM),
            nn.GELU(),
        )

        # Medical text encoder
        self.text_encoder = AutoModel.from_pretrained(
            TEXT_MODEL_NAME
        )

        text_dim = self.text_encoder.config.hidden_size

        self.text_projection = nn.Sequential(
            nn.Linear(text_dim, FUSION_DIM),
            nn.LayerNorm(FUSION_DIM),
            nn.GELU(),
        )

        # Cross-modal attention
        self.fusion = CrossAttentionBlock(
            embed_dim=FUSION_DIM,
            num_heads=NUM_HEADS,
            dropout=0.1,
        )

        # Four-label classifier
        self.classifier = nn.Sequential(
            nn.Linear(FUSION_DIM, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, images, input_ids, attention_mask):
        # Image branch
        image_features = self.image_encoder.forward_features(
            images
        )

        image_tokens = image_features.flatten(2).transpose(1, 2)

        image_tokens = self.image_projection(image_tokens)

        # Text branch
        text_output = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        text_tokens = self.text_projection(
            text_output.last_hidden_state
        )

        # Text queries attend to image features
        fused_tokens = self.fusion(
            query=text_tokens,
            key=image_tokens,
            value=image_tokens,
        )

        fused_features = fused_tokens.mean(dim=1)

        return self.classifier(fused_features)


def load_model():
    device = torch.device("cpu")

    checkpoint_path = (
        "Federated_Data/Global/fedavg_global_model.pt"
    )

    # Initialize architecture and load trained weights
    model = MultimodalMedicalModel(num_classes=NUM_CLASSES)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        TEXT_MODEL_NAME
    )

    return model, tokenizer, device
