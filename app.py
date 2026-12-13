import html
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

st.set_page_config(
    page_title="VisionCaption AI",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { max-width: 1280px; padding-top: 1.6rem; padding-bottom: 3rem; }
.hero {
    padding: 2.2rem 2.4rem; border-radius: 24px; color: white;
    background: linear-gradient(125deg, #101d3a 0%, #173b67 55%, #286b83 100%);
    margin-bottom: 1.35rem;
}
.hero h1 { font-size: 2.25rem; font-weight: 800; margin: 0 0 .4rem; }
.hero p { color: #d8e8f6; margin: 0; font-size: 1.02rem; }
.metric-card {
    background: var(--secondary-background-color); border: 1px solid rgba(128,128,128,.22);
    border-radius: 16px; padding: 1rem 1.1rem; min-height: 105px;
}
.metric-label { color: #8a98a9; font-size: .82rem; margin-bottom: .3rem; }
.metric-value { font-size: 1rem; font-weight: 700; overflow-wrap: anywhere; }
.caption-box {
    background: linear-gradient(120deg, rgba(37,99,235,.10), rgba(14,165,166,.10));
    border: 1px solid rgba(59,130,246,.28); border-radius: 18px;
    padding: 1.25rem 1.4rem; font-size: 1.2rem; line-height: 1.7;
}
.section-title { font-size: 1.12rem; font-weight: 800; margin: .2rem 0 .8rem; }
.small-muted { color: #8a98a9; font-size: .86rem; }
.stButton > button { border-radius: 12px; min-height: 3rem; font-weight: 700; }
div[data-testid="stFileUploader"] { border: 1px dashed rgba(59,130,246,.65); border-radius: 16px; padding: .7rem; }
</style>
""", unsafe_allow_html=True)


# Model definitions — these must match the checkpoint export in the notebook.
class ResNetEncoder(nn.Module):
    def __init__(self, encoded_size=7, encoder_dim=512, fine_tune=True):
        super().__init__()
        resnet = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.adaptive_pool = nn.AdaptiveAvgPool2d((encoded_size, encoded_size))
        self.proj = nn.Linear(2048, encoder_dim)
        for p in self.backbone.parameters():
            p.requires_grad = False
        if fine_tune:
            for p in list(self.backbone.children())[-1].parameters():
                p.requires_grad = True

    def forward(self, images):
        x = self.backbone(images)
        x = self.adaptive_pool(x)
        x = x.permute(0, 2, 3, 1).reshape(x.size(0), -1, x.size(1))
        return F.relu(self.proj(x))


class BahdanauAttention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)

    def forward(self, encoder_out, decoder_hidden):
        scores = self.full_att(torch.tanh(
            self.encoder_att(encoder_out) + self.decoder_att(decoder_hidden).unsqueeze(1)
        )).squeeze(2)
        alpha = F.softmax(scores, dim=1)
        context = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)
        return context, alpha


class DecoderWithAttention(nn.Module):
    def __init__(self, vocab_size, embed_dim, encoder_dim, decoder_dim, attention_dim, dropout=0.3):
        super().__init__()
        self.attention = BahdanauAttention(encoder_dim, decoder_dim, attention_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.f_beta = nn.Linear(decoder_dim, encoder_dim)
        self.decode_step = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim)
        self.fc = nn.Linear(decoder_dim, vocab_size)

    def init_hidden_state(self, encoder_out):
        mean_enc = encoder_out.mean(dim=1)
        return torch.tanh(self.init_h(mean_enc)), torch.tanh(self.init_c(mean_enc))


class TransformerCaptionDecoder(nn.Module):
    def __init__(self, vocab_size, encoder_dim, embed_dim=256, num_heads=4,
                 num_layers=3, ff_dim=1024, dropout=0.3, max_len=40, pad_idx=0):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.position = nn.Embedding(max_len, embed_dim)
        layer = nn.TransformerDecoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.memory_projection = nn.Linear(encoder_dim, embed_dim)
        self.output_norm = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)
        self.max_len = max_len

    def forward(self, encoder_out, captions):
        tokens = captions[:, :-1]
        _, seq_len = tokens.shape
        if seq_len > self.max_len:
            raise ValueError(f"Caption length exceeds max_len={self.max_len}")
        positions = torch.arange(seq_len, device=tokens.device).unsqueeze(0)
        target = self.dropout(self.embedding(tokens) + self.position(positions))
        memory = self.memory_projection(encoder_out)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=tokens.device, dtype=torch.bool), diagonal=1
        )
        decoded = self.transformer(
            tgt=target, memory=memory, tgt_mask=causal_mask,
            tgt_key_padding_mask=tokens.eq(self.pad_idx)
        )
        return self.fc(self.output_norm(decoded)), None


class Vocabulary:
    def __init__(self, itos, special_tokens):
        self.itos = {int(k): v for k, v in itos.items()}
        self.pad_idx = int(special_tokens["pad_idx"])
        self.sos_idx = int(special_tokens["sos_idx"])
        self.eos_idx = int(special_tokens["eos_idx"])

    def decode(self, indices):
        words = []
        for idx in indices:
            idx = int(idx)
            if idx == self.eos_idx:
                break
            if idx not in (self.pad_idx, self.sos_idx):
                words.append(self.itos.get(idx, "<UNK>"))
        return words


@st.cache_resource(show_spinner="Loading the trained image captioning model...")
def load_caption_model(checkpoint_path, device_name):
    device = torch.device(device_name)
    try:
        package = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        package = torch.load(checkpoint_path, map_location=device)

    cfg = package["config"]
    vocab = Vocabulary(package["vocab_itos"], package["special_tokens"])
    encoder = ResNetEncoder(
        encoded_size=7,
        encoder_dim=cfg["encoder_dim"],
        fine_tune=cfg.get("fine_tune_encoder", True),
    )

    if package["architecture"] == "lstm":
        decoder = DecoderWithAttention(
            vocab_size=package["vocab_size"],
            embed_dim=cfg["embed_dim"],
            encoder_dim=cfg["encoder_dim"],
            decoder_dim=cfg["decoder_dim"],
            attention_dim=cfg["attention_dim"],
            dropout=cfg["dropout"],
        )
    elif package["architecture"] == "transformer":
        decoder = TransformerCaptionDecoder(
            vocab_size=package["vocab_size"],
            encoder_dim=cfg["encoder_dim"],
            embed_dim=cfg["embed_dim"],
            num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"],
            ff_dim=cfg["ff_dim"],
            dropout=cfg["dropout"],
            max_len=cfg["max_len"],
            pad_idx=vocab.pad_idx,
        )
    else:
        raise ValueError(f"Unsupported architecture: {package['architecture']}")

    class CaptionModel(nn.Module):
        def __init__(self, encoder, decoder):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder

    model = CaptionModel(encoder, decoder)
    model.load_state_dict(package["model_state"], strict=True)
    model.to(device).eval()

    image_transform = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=package["normalization"]["mean"],
            std=package["normalization"]["std"],
        ),
    ])
    return model, vocab, image_transform, package, device


def generate_caption(model, image_tensor, vocab, architecture, device, max_len=25):
    image = image_tensor.unsqueeze(0).to(device)
    with torch.inference_mode():
        encoder_out = model.encoder(image)
        if architecture == "lstm":
            hidden, cell = model.decoder.init_hidden_state(encoder_out)
            current = torch.tensor([vocab.sos_idx], device=device)
            generated = []
            for _ in range(max_len):
                embedding = model.decoder.embedding(current)
                context, _ = model.decoder.attention(encoder_out, hidden)
                gate = torch.sigmoid(model.decoder.f_beta(hidden))
                decoder_input = torch.cat([embedding, gate * context], dim=1)
                hidden, cell = model.decoder.decode_step(decoder_input, (hidden, cell))
                next_id = int(model.decoder.fc(hidden).argmax(dim=1).item())
                if next_id == vocab.eos_idx:
                    break
                generated.append(next_id)
                current = torch.tensor([next_id], device=device)
        else:
            generated = [vocab.sos_idx]
            for _ in range(max_len):
                tokens = torch.tensor(
                    [generated + [vocab.pad_idx]], dtype=torch.long, device=device
                )
                logits, _ = model.decoder(encoder_out, tokens)
                next_id = int(logits[0, -1].argmax().item())
                if next_id == vocab.eos_idx:
                    break
                generated.append(next_id)
            generated = generated[1:]
    return " ".join(vocab.decode(generated))


# Sidebar controls
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.caption("VisionCaption AI")
    checkpoint_path = st.text_input(
        "Model checkpoint path",
        value="best_image_captioning_model.pth",
        help="Place the checkpoint next to app.py or enter its full path.",
    )
    max_len = st.slider("Maximum caption length", 10, 40, 25)
    st.divider()
    st.markdown("### About the model")
    st.write(
        "ResNet-50 extracts visual features. The selected decoder "
        "(LSTM with Bahdanau Attention or Transformer) generates the caption."
    )
    st.caption("Dataset: Flickr8k · Framework: PyTorch")

# Header
st.markdown("""
<div class="hero">
  <h1>VisionCaption AI</h1>
  <p>Turn images into natural-language descriptions using deep learning.</p>
</div>
""", unsafe_allow_html=True)

device_name = "cuda" if torch.cuda.is_available() else "cpu"
if not Path(checkpoint_path).is_file():
    st.error(f"Model checkpoint not found: `{checkpoint_path}`")
    st.info(
        "Run the model export cell in your notebook, then place "
        "`best_image_captioning_model.pth` in the same folder as `app.py`."
    )
    st.stop()

try:
    model, vocab, image_transform, package, device = load_caption_model(
        checkpoint_path, device_name
    )
except Exception as exc:
    st.error("The model could not be loaded. Check that the checkpoint matches the notebook architecture.")
    st.exception(exc)
    st.stop()

architecture_name = (
    "ResNet-50 + Bahdanau Attention + LSTM"
    if package["architecture"] == "lstm"
    else "ResNet-50 + Transformer Decoder"
)
m1, m2, m3 = st.columns(3)
for col, label, value in [
    (m1, "Selected architecture", architecture_name),
    (m2, "Vocabulary size", f'{package["vocab_size"]:,} tokens'),
    (m3, "Runtime device", str(device).upper()),
]:
    with col:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{html.escape(value)}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")
left, right = st.columns([1.05, 1], gap="large")

with left:
    st.markdown('<div class="section-title">📤 Upload an image</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Choose a JPG, JPEG, or PNG image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
    )
    pil_image = None
    if uploaded_file is not None:
        try:
            pil_image = Image.open(uploaded_file).convert("RGB")
            st.image(pil_image, caption="Input image", use_container_width=True)
        except Exception:
            st.error("The uploaded file is not a valid image.")

with right:
    st.markdown('<div class="section-title">✨ Generated caption</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="caption-box">Your image description will appear here after generation.</div>',
        unsafe_allow_html=True,
    )
    generate_clicked = st.button(
        "✨ Generate caption",
        type="primary",
        use_container_width=True,
        disabled=pil_image is None,
    )
    if generate_clicked and pil_image is not None:
        with st.spinner("Analyzing the image and generating a caption..."):
            try:
                tensor = image_transform(pil_image)
                caption = generate_caption(
                    model, tensor, vocab, package["architecture"], device, max_len=max_len
                )
                if not caption.strip():
                    caption = "The model could not generate a clear caption for this image."
                st.session_state["last_caption"] = caption
            except Exception as exc:
                st.error("Caption generation failed.")
                st.exception(exc)

    if st.session_state.get("last_caption"):
        safe_caption = html.escape(st.session_state["last_caption"])
        st.markdown(
            f'<div class="caption-box" style="text-align:left;">{safe_caption}</div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "⬇️ Download caption (.txt)",
            data=st.session_state["last_caption"].encode("utf-8"),
            file_name="image_caption.txt",
            mime="text/plain",
            use_container_width=True,
        )

st.divider()
st.markdown('<div class="section-title">How it works</div>', unsafe_allow_html=True)
steps = st.columns(4)
for col, number, title, description in zip(
    steps,
    ["01", "02", "03", "04"],
    ["Upload", "Feature extraction", "Context modeling", "Caption generation"],
    [
        "Provide an image from your device.",
        "ResNet-50 extracts visual features.",
        "Attention or Transformer models image context.",
        "The decoder generates a natural-language description.",
    ],
):
    with col:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">{number}</div>'
            f'<div class="metric-value">{title}</div>'
            f'<div class="small-muted">{description}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown(
    '<p class="small-muted" style="text-align:center;margin-top:2rem;">'
    'Image Captioning Project · Flickr8k · PyTorch · Streamlit</p>',
    unsafe_allow_html=True,
)
