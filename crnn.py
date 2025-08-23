# crnn.py
# Scratch-AID 용 모델 정의 파일 (GPU 지원, 기존 구조 유지, CNN 시간축 벡터화 최적화)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from d2l import torch as d2l
from Resnet2D import resnet18  # Resnet2D.py에 정의된 함수 사용 (1채널 conv1)

# ───────────────── Positional Encoding (Transformer용) ─────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, num_hiddens, dropout, max_len=1000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.P = torch.zeros((1, max_len, num_hiddens))
        X = torch.arange(max_len, dtype=torch.float32).reshape(-1, 1) / \
            torch.pow(10000, torch.arange(0, num_hiddens, 2, dtype=torch.float32) / num_hiddens)
        self.P[:, :, 0::2] = torch.sin(X)
        self.P[:, :, 1::2] = torch.cos(X)

    def forward(self, X):
        # X: [B, T, C] (여기서는 Transformer 경로에서만 사용)
        return self.dropout(X + self.P[:, :X.shape[1], :].to(X.device))


# ───────────────── 베이스/트랜스포머 모듈 (기존 유지) ─────────────────
class ModelBase(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.embedding_size = args.embedding_size
        self.hidden_size = args.hidden_size
        self.attention_size = args.attention_size
        self.attention_head = args.attention_head
        self.norm_shape = [args.embedding_size]
        self.ffn_num_input = args.ffn_num_input
        self.ffn_num_hiddens = args.ffn_num_hiddens
        self.dropout_rate = args.dropout_rate
        self.num_layers = args.num_layers
        self.num_classes = args.num_classes


class GIT2(ModelBase):
    def __init__(self, args):
        super().__init__(args)
        self.pos_encoding = PositionalEncoding(self.embedding_size, self.dropout_rate)
        self.blks = nn.Sequential()
        for i in range(self.num_layers):
            self.blks.add_module(
                f"block{i}",
                d2l.EncoderBlock(
                    self.embedding_size, self.embedding_size, self.embedding_size,
                    self.embedding_size, self.norm_shape, self.ffn_num_input,
                    self.ffn_num_hiddens, self.attention_head, self.dropout_rate, use_bias=False
                )
            )
        self.layer_dropout_1 = nn.Dropout(p=self.dropout_rate)
        self.layer_w_1 = nn.Linear(self.embedding_size, self.hidden_size)
        self.layer_dropout_2 = nn.Dropout(p=self.dropout_rate)
        self.layer_w_2 = nn.Linear(self.hidden_size, self.num_classes)

    def forward(self, X):
        # X: [B, T, C] 임베딩
        X = self.pos_encoding(X * math.sqrt(self.embedding_size))
        self.attention_weights = []
        for blk in self.blks:
            X = blk(X, valid_lens=None)
            self.attention_weights.append(blk.attention.attention.attention_weights)
        emb_sga = torch.mean(X, 1)  # [B, C]
        hid_tmr = self.layer_w_1(self.layer_dropout_1(F.relu(emb_sga)))
        preds = self.layer_w_2(self.layer_dropout_2(F.relu(hid_tmr)))
        return preds


# ───────────────── CNN + RNN (CRNN) ─────────────────
class CNNEncoder(nn.Module):
    """
    시간축 벡터화 최적화 버전:
      입력  [B, T, 1, H, W]
      출력  [B, T, D]   (D=cnn_out_dim)
    Resnet2D.resnet18은 conv1이 1채널 입력을 받도록 정의되어 있음.
    """
    def __init__(self, cnn_out_dim=256, drop_prob=0.3, bn_momentum=0.01):
        super().__init__()
        backbone = resnet18(pretrained=False)  # Resnet2D는 conv1: in_channels=1
        # 분류 헤드 제거하고 CNN 본체만 사용
        self.cnn = nn.Sequential(*list(backbone.children())[:-1])  # [B, C, 1, 1]
        in_feat = backbone.fc.in_features  # Resnet2D에서 256 (BasicBlock exp=1)
        self.fc = nn.Sequential(
            nn.Linear(in_feat, 256),
            nn.BatchNorm1d(256, momentum=bn_momentum),
            nn.ReLU(),
            nn.Dropout(p=drop_prob),
            nn.Linear(256, cnn_out_dim)
        )

    def forward(self, x_3d):
        # x_3d: [B, T, 1, H, W] (그레이스케일)
        B, T, C, H, W = x_3d.shape
        assert C == 1, f"Resnet2D is configured for 1-channel input, got C={C}"
        x = x_3d.reshape(B * T, C, H, W)   # [B*T, 1, H, W]
        x = self.cnn(x)                    # [B*T, C', 1, 1]
        x = torch.flatten(x, 1)            # [B*T, C']
        x = self.fc(x)                     # [B*T, D]
        x = x.view(B, T, -1)               # [B, T, D]
        return x


class RNNDecoder(nn.Module):
    """
    입력  [B, T, D], 출력 [B, num_classes]
    기본은 양방향 GRU 3층, 마지막 타임스텝 특성 사용.
    """
    def __init__(self, use_gru=True, cnn_out_dim=256, rnn_hidden_layers=3,
                 rnn_hidden_nodes=256, num_classes=2, drop_prob=0.3, bidirectional=True):
        super().__init__()
        rnn = nn.GRU if use_gru else nn.LSTM
        self.rnn = rnn(
            input_size=cnn_out_dim,
            hidden_size=rnn_hidden_nodes,
            num_layers=rnn_hidden_layers,
            batch_first=True,
            bidirectional=bidirectional
        )
        dim_factor = 2 if bidirectional else 1
        self.fc = nn.Sequential(
            nn.Linear(rnn_hidden_nodes * dim_factor, 256),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(256, num_classes)
        )

    def forward(self, x_rnn):
        # x_rnn: [B, T, D]
        self.rnn.flatten_parameters()
        rnn_out, _ = self.rnn(x_rnn, None)    # [B, T, H*dir]
        return self.fc(rnn_out[:, -1, :])     # 마지막 타임스텝


class RNNDecoder_byframe(nn.Module):
    """
    프레임 단위 분류가 필요할 때를 위한 별도 디코더(현재 구현은 시퀀스 끝 기준과 동일).
    필요 없으면 사용하지 않아도 무방.
    """
    def __init__(self, use_gru=True, cnn_out_dim=256, rnn_hidden_layers=3,
                 rnn_hidden_nodes=256, num_classes=2, drop_prob=0.3, bidirectional=True):
        super().__init__()
        rnn = nn.GRU if use_gru else nn.LSTM
        self.rnn = rnn(
            input_size=cnn_out_dim,
            hidden_size=rnn_hidden_nodes,
            num_layers=rnn_hidden_layers,
            batch_first=True,
            bidirectional=bidirectional
        )
        dim_factor = 2 if bidirectional else 1
        self.fc = nn.Sequential(
            nn.Linear(rnn_hidden_nodes * dim_factor, 256),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(256, num_classes)
        )

    def forward(self, x_rnn):
        self.rnn.flatten_parameters()
        rnn_out, _ = self.rnn(x_rnn, None)
        return self.fc(rnn_out[:, -1, :])


class CRNN(nn.Module):
    """
    최종 모델: CNNEncoder + RNNDecoder
    입력  [B, T, 1, H, W]  → 출력 [B, num_classes]
    """
    def __init__(self, num_classes=2, cnn_encoder=None, rnn_decoder=None):
        super().__init__()
        self.cnn = cnn_encoder if cnn_encoder is not None else CNNEncoder()
        self.rnn = rnn_decoder if rnn_decoder is not None else RNNDecoder(num_classes=num_classes)

    def forward(self, x):
        # x: [B, T, 1, H, W]
        x = self.cnn(x)   # [B, T, D]
        x = self.rnn(x)   # [B, num_classes]
        return x
