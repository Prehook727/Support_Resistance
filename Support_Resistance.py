import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import os
import copy
from sklearn.metrics import label_ranking_average_precision_score  # 实际未使用，可保留

# ==================== 0. 全局配置 ====================
class Config:
    # 数据
    csv_path = r"D:\WORK\categories\category3\000001.csv"          # 替换为你的OHLCV CSV路径
    symbol_col = None                   # 若有多标的，指定列名；否则None
    date_col = "date"
    ohlcv_cols = ["open","high","low","close","volume"]
    seq_len = 60                        # 历史窗口长度（K线根数）
    future_horizon = 10                 # 未来窗口长度（用于打标签）
    reversal_alpha = 0.5                # 反转确认阈值（以ATR为单位）
    train_ratio = 0.7
    val_ratio = 0.15

    # 特征
    atr_period = 14
    volume_ma_period = 20
    rolling_norm_window = 100           # 滚动归一化窗口

    # 候选价格
    candidate_mode = "high_low"         # 从历史窗口的最高价、最低价中生成

    # 模型
    d_model = 64
    nhead = 4
    num_layers = 3
    dropout = 0.1
    price_scale = 0.02

    # 训练
    batch_size = 32
    epochs = 100
    lr = 0.001
    weight_decay = 1e-5
    margin = 0.2
    patience = 15                       # 早停耐心
    device = "cuda" if torch.cuda.is_available() else "cpu"

cfg = Config()

# ==================== 1. 数据准备（特征工程） ====================
def load_and_preprocess(csv_path):
    """
    从CSV读取原始OHLCV数据，完成特征工程，返回带有全部特征的DataFrame。
    要求CSV至少包含：datetime, open, high, low, close, volume
    若有多个标的（symbol列），会分别处理并拼接。
    """
    df = pd.read_csv(csv_path)
    df[cfg.date_col] = pd.to_datetime(df[cfg.date_col])
    df = df.sort_values(cfg.date_col).reset_index(drop=True)

    # 如果有多标的，分组处理
    if cfg.symbol_col and cfg.symbol_col in df.columns:
        groups = df.groupby(cfg.symbol_col)
        processed = []
        for _, group in groups:
            group = group.sort_values(cfg.date_col)
            group = compute_features(group)
            processed.append(group)
        df = pd.concat(processed, ignore_index=True)
    else:
        df = compute_features(df)
    return df

def compute_features(df):
    """为单标的DataFrame添加所有衍生特征，返回去除NaN后的DataFrame"""
    df = df.copy()
    o, h, l, c, v = cfg.ohlcv_cols

    # 1. 价格特征
    df['prev_close'] = df[c].shift(1)
    df['price_change'] = (df[c] - df['prev_close']) / df['prev_close']
    df['range'] = (df[h] - df[l]) / df[c]

    # 2. 波动率 (ATR)
    prev_close = df['prev_close']
    tr1 = df[h] - df[l]
    tr2 = (df[h] - prev_close).abs()
    tr3 = (df[l] - prev_close).abs()
    df['true_range'] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['atr'] = df['true_range'].rolling(cfg.atr_period).mean()
    df['atr_ratio'] = df['atr'] / df['atr'].rolling(60).mean()

    # 3. 成交量
    df['volume_smooth'] = np.log1p(df[v])
    df['vol_ratio'] = df[v] / df[v].rolling(cfg.volume_ma_period).mean()

    # 4. 时间特征（星期循环编码）
    df['day_of_week'] = df[cfg.date_col].dt.dayofweek
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

    # 5. 先验价格水平特征
    df['close_round_01'] = (df[c] % 0.1 < 0.005).astype(float)
    df['close_round_1']  = (df[c] % 1.0 < 0.05).astype(float)
    df['is_20d_high'] = (df[h] == df[h].rolling(20).max()).astype(float)
    df['is_20d_low']  = (df[l] == df[l].rolling(20).min()).astype(float)

    # 移除含有NaN的行（由于rolling计算产生）
    df.dropna(inplace=True)
    return df

# 滚动归一化函数
def rolling_normalize(series, window=100):
    roll_mean = series.rolling(window, min_periods=1).mean()
    roll_std = series.rolling(window, min_periods=1).std().replace(0, 1e-6)
    return (series - roll_mean) / roll_std

def normalize_features(df):
    """对价格相关列进行滚动Z-Score归一化，并更新DataFrame"""
    df = df.copy()
    price_cols = ['high', 'low', 'close']
    for col in price_cols:
        df[f'norm_{col}'] = rolling_normalize(df[col], cfg.rolling_norm_window)
    feature_cols = [
        'norm_high', 'norm_low', 'norm_close',
        'price_change', 'range',
        'atr_ratio', 'volume_smooth', 'vol_ratio',
        'day_sin', 'day_cos',
        'close_round_01', 'close_round_1',
        'is_20d_high', 'is_20d_low'
    ]
    # 保留原始high,low,close,atr用于生成候选价和标签 (未归一化)
    df = df[['high','low','close','atr'] + feature_cols]
    df.dropna(inplace=True)
    return df

# ==================== 2. 数据集与样本生成 ====================
class SRDataset(Dataset):
    """
    输入: DataFrame包含特征列及原始high,low,close,atr
    """
    def __init__(self, df, seq_len, future_horizon, reversal_alpha):
        self.seq_len = seq_len
        self.future_horizon = future_horizon
        self.alpha = reversal_alpha

        # 提取特征矩阵 (已归一化)
        self.features = df.iloc[:, 4:].values.astype(np.float32)  # 跳过high,low,close,atr四列
        self.raw_high = df['high'].values
        self.raw_low = df['low'].values
        self.raw_close = df['close'].values
        self.atr = df['atr'].values

        self.valid_indices = list(range(seq_len, len(df) - future_horizon))

    def __len__(self):
        return len(self.valid_indices)

    def _extract_candidates(self, high_seq, low_seq):
        if cfg.candidate_mode == "high_low":
            candidates = np.unique(np.concatenate([high_seq, low_seq]))
        return candidates

    def _generate_label(self, candidates, future_high, future_low, future_close, current_atr, direction):
        labels = np.zeros(len(candidates), dtype=np.float32)
        thresh = self.alpha * current_atr
        
        for i, p in enumerate(candidates):
            if direction == 'resistance':
                breached = future_high > p
                if not np.any(breached): 
                    continue
                idx = np.argmax(breached)
                if idx + 1 < len(future_close):
                    after = future_close[idx+1:]
                    if len(after) > 0 and np.any(after < p - thresh):
                        labels[i] = 1.0
            else: # support
                breached = future_low < p
                if not np.any(breached): 
                    continue
                idx = np.argmax(breached)
                if idx + 1 < len(future_close):
                    after = future_close[idx+1:]
                    if len(after) > 0 and np.any(after > p + thresh):
                        labels[i] = 1.0
        return labels

    def __getitem__(self, idx):
        t = self.valid_indices[idx]
        # 历史序列 (特征窗口)
        feat_seq = self.features[t - self.seq_len : t]
        # 候选价格：基于该窗口内的原始最高价/最低价
        high_seq = self.raw_high[t - self.seq_len : t]
        low_seq  = self.raw_low[t - self.seq_len : t]
        candidates_raw = self._extract_candidates(high_seq, low_seq)

        # ★ 修正1：候选价格归一化 —— 转换为相对于当前收盘价的相对变化率
        current_close = self.raw_close[t - 1]  # 窗口最后一根K线收盘价
        candidates_norm = (candidates_raw - current_close) / (current_close + 1e-8)

        # 未来数据用于标签
        fut_high = self.raw_high[t : t + self.future_horizon]
        fut_low  = self.raw_low[t : t + self.future_horizon]
        fut_close = self.raw_close[t : t + self.future_horizon]
        current_atr = self.atr[t-1]
        
        label_r = self._generate_label(candidates_raw, fut_high, fut_low, fut_close, current_atr, 'resistance')
        label_s = self._generate_label(candidates_raw, fut_high, fut_low, fut_close, current_atr, 'support')

        return {
            'seq': torch.tensor(feat_seq),
            'candidates': torch.tensor(candidates_norm, dtype=torch.float32),  # 归一化后的候选价
            'label_r': torch.tensor(label_r),
            'label_s': torch.tensor(label_s)
        }

def collate_fn(batch):
    """填充候选价格为相同长度"""
    seq = torch.stack([item['seq'] for item in batch])
    cand_list = [item['candidates'] for item in batch]
    max_len = max(len(c) for c in cand_list)
    B = len(batch)
    cand_padded = torch.zeros(B, max_len, dtype=torch.float32)
    label_r = torch.zeros(B, max_len, dtype=torch.float32)
    label_s = torch.zeros(B, max_len, dtype=torch.float32)
    mask = torch.zeros(B, max_len, dtype=torch.bool)
    
    for i, item in enumerate(batch):
        n = len(item['candidates'])
        cand_padded[i, :n] = item['candidates']
        label_r[i, :n] = item['label_r']
        label_s[i, :n] = item['label_s']
        mask[i, :n] = True
    return seq, cand_padded, label_r, label_s, mask

# ==================== 3. 模型 (双头输出) ====================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)]

class PriceAwareEmbedding(nn.Module):
    def __init__(self, input_dim, d_model, price_scale=0.02):
        super().__init__()
        self.linear = nn.Linear(input_dim, d_model)
        self.price_gate = nn.Parameter(torch.tensor(price_scale))

    def forward(self, x):
        feat = self.linear(x)
        # 利用norm_high作为价格代表，添加距离感知
        price = x[:, :, 0]
        current_price = price[:, -1:]
        dist = (price - current_price) / (current_price.abs() + 1e-6) * self.price_gate
        feat = feat + dist.unsqueeze(-1)
        return feat

class SupportResistanceModel(nn.Module):
    """
    双头模型：分别输出支撑分数和压力分数
    """
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=3, dropout=0.1):
        super().__init__()
        self.embedding = PriceAwareEmbedding(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # 两个独立的score head
        self.resistance_head = nn.Sequential(
            nn.Linear(d_model + 1, 32),  # +1 为归一化候选价
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        self.support_head = nn.Sequential(
            nn.Linear(d_model + 1, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, seq, candidates, mask=None):
        """
        seq: [B, L, F]
        candidates: [B, N]  已归一化（相对变化率）
        mask: [B, N] 布尔掩码
        """
        x = self.embedding(seq)
        x = self.pos_encoder(x)
        memory = self.transformer(x)                     # [B, L, d_model]
        global_feat = memory[:, -1, :]                   # [B, d_model]
        N = candidates.size(1)
        global_feat_rep = global_feat.unsqueeze(1).expand(-1, N, -1)
        price_rep = candidates.unsqueeze(-1)
        combined = torch.cat([global_feat_rep, price_rep], dim=-1)

        res_scores = self.resistance_head(combined).squeeze(-1)   # [B, N]
        sup_scores = self.support_head(combined).squeeze(-1)      # [B, N]

        if mask is not None:
            res_scores = res_scores.masked_fill(~mask, float('-inf'))
            sup_scores = sup_scores.masked_fill(~mask, float('-inf'))
        return res_scores, sup_scores

# ==================== 4. 损失与评估指标（已修复） ====================
class PairwiseRankingLoss(nn.Module):
    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin

    def forward(self, scores, labels, mask=None):
        B, N = scores.shape
        losses = []
        for b in range(B):
            if mask is not None:
                valid = mask[b]
                s = scores[b][valid]
                l = labels[b][valid]
            else:
                s = scores[b]
                l = labels[b]
                
            pos = s[l == 1]
            neg = s[l == 0]
            
            if len(pos) == 0 or len(neg) == 0:
                continue
                
            pos_exp = pos.unsqueeze(1).expand(-1, len(neg))
            neg_exp = neg.unsqueeze(0).expand(len(pos), -1)
            diff = pos_exp - neg_exp
            loss_per_pair = F.relu(self.margin - diff)
            losses.append(loss_per_pair.mean())
            
        if len(losses) == 0:
            return torch.tensor(0.0, requires_grad=True, device=scores.device)
        return torch.stack(losses).mean()

def compute_metrics(res_scores, sup_scores, label_r, label_s, mask=None):
    """
    分别计算支撑和压力任务的指标，并返回它们的均值。
    修正了Recall@1计算方式，并加入了区间评估指标的容错正确应用。
    """
    metrics = {}
    for task, scores, labels in [('resistance', res_scores, label_r),
                                 ('support', sup_scores, label_s)]:
        batch_size = scores.size(0)
        p1_sum = 0.0
        r1_sum = 0.0
        mrr_sum = 0.0
        count = 0

        # 区间指标累积
        int_prec_list, int_recall_list, int_f1_list = [], [], []

        for b in range(batch_size):
            if mask is not None:
                valid = mask[b]
                s = scores[b][valid]
                l = labels[b][valid]
            else:
                s = scores[b]
                l = labels[b]
            
            if len(l) == 0 or l.sum() == 0:
                continue

            order = torch.argsort(s, descending=True)
            ranked_labels = l[order].cpu().numpy()
            top1_label = ranked_labels[0]
            total_pos = ranked_labels.sum()

            # Precision@1
            p1_sum += top1_label
            # ★ 修正2：正确的Recall@1 = 是否在第1位 / 真实正样本总数
            r1_sum += (top1_label / max(total_pos, 1e-6))
            
            # MRR
            pos_ranks = np.where(ranked_labels == 1)[0]
            if len(pos_ranks) > 0:
                first_rank = pos_ranks[0] + 1
                mrr_sum += 1.0 / first_rank
            count += 1

            # ★ 修正3：区间容错指标 —— 正确使用容错区间
            top_k = min(5, len(s))
            top_k_indices = torch.topk(s, k=top_k, largest=True).indices.cpu().numpy()
            true_pos_indices = np.where(l.cpu().numpy() == 1)[0]

            # 容错区间：对每个预测位置，将其±容错范围内的索引视为预测阳性
            tolerance = 1  # 容错半径（候选数量单位），也可设为动态
            predicted_set = set()
            for idx in top_k_indices:
                for i in range(max(0, idx - tolerance), min(len(l), idx + tolerance + 1)):
                    predicted_set.add(i)
            true_set = set(true_pos_indices)

            # 实际预测集合取top_k精确位置（若希望完全使用容错区间，可改为predicted_set）
            # 这里同时计算两种：严格与容错。我们返回容错版本的指标。
            intersection = true_set.intersection(predicted_set)
            prec = len(intersection) / len(predicted_set) if len(predicted_set) > 0 else 0.0
            rec = len(intersection) / len(true_set) if len(true_set) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            int_prec_list.append(prec)
            int_recall_list.append(rec)
            int_f1_list.append(f1)

        if count == 0:
            metrics[task] = (0, 0, 0, 0, 0, 0)
        else:
            metrics[task] = (
                p1_sum / count,
                r1_sum / count,
                mrr_sum / count,
                np.mean(int_prec_list) if int_prec_list else 0.0,
                np.mean(int_recall_list) if int_recall_list else 0.0,
                np.mean(int_f1_list) if int_f1_list else 0.0
            )
    # 合并：可以对两个任务取平均
    avg_p1 = (metrics['resistance'][0] + metrics['support'][0]) / 2
    avg_r1 = (metrics['resistance'][1] + metrics['support'][1]) / 2
    avg_mrr = (metrics['resistance'][2] + metrics['support'][2]) / 2
    avg_int_prec = (metrics['resistance'][3] + metrics['support'][3]) / 2
    avg_int_recall = (metrics['resistance'][4] + metrics['support'][4]) / 2
    avg_int_f1 = (metrics['resistance'][5] + metrics['support'][5]) / 2
    return avg_p1, avg_r1, avg_mrr, avg_int_prec, avg_int_recall, avg_int_f1

# ==================== 5. 训练与验证 ====================
def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for seq, cand, label_r, label_s, mask in dataloader:
        seq, cand, label_r, label_s, mask = seq.to(device), cand.to(device), \
                                            label_r.to(device), label_s.to(device), mask.to(device)
        optimizer.zero_grad()
        res_scores, sup_scores = model(seq, cand, mask)
        # ★ 修正4：同时训练支撑和压力两个任务
        loss_r = criterion(res_scores, label_r, mask)
        loss_s = criterion(sup_scores, label_s, mask)
        loss = loss_r + loss_s
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

@torch.no_grad()
def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_p1, all_r1, all_mrr = [], [], []
    all_int_prec, all_int_recall, all_int_f1 = [], [], []
    for seq, cand, label_r, label_s, mask in dataloader:
        seq, cand, label_r, label_s, mask = seq.to(device), cand.to(device), \
                                            label_r.to(device), label_s.to(device), mask.to(device)
        res_scores, sup_scores = model(seq, cand, mask)
        loss_r = criterion(res_scores, label_r, mask)
        loss_s = criterion(sup_scores, label_s, mask)
        loss = loss_r + loss_s
        total_loss += loss.item()
        p1, r1, mrr, int_prec, int_recall, int_f1 = compute_metrics(res_scores, sup_scores,
                                                                    label_r, label_s, mask)
        all_p1.append(p1)
        all_r1.append(r1)
        all_mrr.append(mrr)
        all_int_prec.append(int_prec)
        all_int_recall.append(int_recall)
        all_int_f1.append(int_f1)
    avg_loss = total_loss / len(dataloader)
    avg_p1 = np.mean(all_p1)
    avg_r1 = np.mean(all_r1)
    avg_mrr = np.mean(all_mrr)
    avg_int_prec = np.mean(all_int_prec)
    avg_int_recall = np.mean(all_int_recall)
    avg_int_f1 = np.mean(all_int_f1)
    return avg_loss, avg_p1, avg_r1, avg_mrr, avg_int_prec, avg_int_recall, avg_int_f1

# ==================== 6. 推理函数 (使用双头) ====================
def cluster_candidates(prices, min_distance_ratio=0.005, current_price=None):
    """
    将过于接近的候选价格聚合成一个代表价格（取均值）。
    min_distance_ratio: 最小间距占当前价格的比例。
    """
    if current_price is None or len(prices) == 0:
        return np.array([])
    prices = np.sort(prices)
    min_dist = current_price * min_distance_ratio
    clusters = []
    current_cluster = [prices[0]]
    for p in prices[1:]:
        if p - current_cluster[-1] < min_dist:
            current_cluster.append(p)
        else:
            clusters.append(np.mean(current_cluster))
            current_cluster = [p]
    clusters.append(np.mean(current_cluster))
    return np.array(clusters)


def get_latest_prediction_with_types(csv_path, model_path="sr_transformer_best.pt",
                                     interval_width=0.02, top_k=5):
    # ========== 加载和预处理 ==========
    df_full = load_and_preprocess(csv_path)
    df_norm = normalize_features(df_full)

    seq_len = cfg.seq_len
    if len(df_norm) < seq_len:
        raise ValueError(f"数据不足，至少需要{seq_len}个数据点")

    features = df_norm.iloc[:, 4:].values.astype(np.float32)
    raw_high = df_norm['high'].values
    raw_low  = df_norm['low'].values
    raw_close = df_norm['close'].values

    # 最后窗口
    latest_features = features[-seq_len:].reshape(1, seq_len, -1)
    latest_raw_high = raw_high[-seq_len:]
    latest_raw_low  = raw_low[-seq_len:]
    current_close   = raw_close[-1]
    current_date    = df_full[cfg.date_col].iloc[-1]

    # ========== 生成候选池并按价格拆分 ==========
    all_candidates = np.unique(np.concatenate([latest_raw_high, latest_raw_low]))
    # 支撑候选：严格小于当前价
    sup_raw = all_candidates[all_candidates < current_close]
    # 压力候选：严格大于当前价
    res_raw = all_candidates[all_candidates > current_close]

    # ========== 加载模型 ==========
    input_dim = features.shape[1]
    model = SupportResistanceModel(input_dim, d_model=cfg.d_model, nhead=cfg.nhead,
                                   num_layers=cfg.num_layers, dropout=cfg.dropout)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=cfg.device))
        print(f"模型已从 {model_path} 加载")
    else:
        print(f"未找到模型文件 {model_path}，请先训练模型")
        return None, None, None, None, None, None
    model.to(cfg.device)
    model.eval()

    # ========== 推理并聚类 ==========
    support_intervals, sup_probs = [], []
    resistance_intervals, res_probs = [], []

    with torch.no_grad():
        seq_tensor = torch.tensor(latest_features, dtype=torch.float32).to(cfg.device)

        # --- 支撑位 ---
        if len(sup_raw) > 0:
            # 聚类，避免密集输出
            sup_clustered = cluster_candidates(sup_raw, min_distance_ratio=0.005,
                                               current_price=current_close)
            sup_norm = (sup_clustered - current_close) / (current_close + 1e-8)
            sup_tensor = torch.tensor(sup_norm, dtype=torch.float32).unsqueeze(0).to(cfg.device)
            mask_sup = torch.ones_like(sup_tensor, dtype=torch.bool)
            _, sup_scores = model(seq_tensor, sup_tensor, mask_sup)   # 支撑头
            sup_probs_all = torch.sigmoid(sup_scores).cpu().numpy()[0]

            # 取 top_k
            order = np.argsort(sup_probs_all)[::-1][:top_k]
            sup_probs = sup_probs_all[order]
            sup_levels = sup_clustered[order]
            support_intervals = [(p - p * interval_width / 2, p + p * interval_width / 2)
                                 for p in sup_levels]

        # --- 压力位 ---
        if len(res_raw) > 0:
            res_clustered = cluster_candidates(res_raw, min_distance_ratio=0.005,
                                               current_price=current_close)
            res_norm = (res_clustered - current_close) / (current_close + 1e-8)
            res_tensor = torch.tensor(res_norm, dtype=torch.float32).unsqueeze(0).to(cfg.device)
            mask_res = torch.ones_like(res_tensor, dtype=torch.bool)
            res_scores, _ = model(seq_tensor, res_tensor, mask_res)   # 阻力头
            res_probs_all = torch.sigmoid(res_scores).cpu().numpy()[0]

            order = np.argsort(res_probs_all)[::-1][:top_k]
            res_probs = res_probs_all[order]
            res_levels = res_clustered[order]
            resistance_intervals = [(p - p * interval_width / 2, p + p * interval_width / 2)
                                    for p in res_levels]

    return (support_intervals, sup_probs,
            resistance_intervals, res_probs,
            current_close, current_date)
# ==================== 7. 主训练流程 ====================
def main_training_loop():
    device = cfg.device
    print(f"Using device: {device}")

    model_save_path = "sr_transformer_best.pt"
    if os.path.exists(model_save_path):
        print(f"发现已训练模型 {model_save_path}，跳过训练过程")
        return

    print("未发现已训练模型，开始训练...")
    
    # 1. 加载并预处理数据
    print("Loading and preprocessing data...")
    df_full = load_and_preprocess(cfg.csv_path)
    df_norm = normalize_features(df_full)

    # 2. 按时间划分训练/验证/测试
    n_total = len(df_norm)
    train_end = int(n_total * cfg.train_ratio)
    val_end = int(n_total * (cfg.train_ratio + cfg.val_ratio))
    train_df = df_norm.iloc[:train_end]
    val_df   = df_norm.iloc[train_end:val_end]
    test_df  = df_norm.iloc[val_end:]

    print(f"Data sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # 3. 构建数据集和DataLoader
    train_dataset = SRDataset(train_df, cfg.seq_len, cfg.future_horizon, cfg.reversal_alpha)
    val_dataset   = SRDataset(val_df, cfg.seq_len, cfg.future_horizon, cfg.reversal_alpha)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader   = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)

    # 4. 初始化模型
    input_dim = train_dataset.features.shape[1]
    model = SupportResistanceModel(input_dim, d_model=cfg.d_model, nhead=cfg.nhead,
                                   num_layers=cfg.num_layers, dropout=cfg.dropout)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = PairwiseRankingLoss(margin=cfg.margin)

    # 5. 训练循环 + 早停
    best_val_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(cfg.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, p1, r1, mrr, int_prec, int_recall, int_f1 = validate_epoch(model, val_loader, criterion, device)

        print(f"Epoch {epoch+1:3d}/{cfg.epochs} | Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | P@1: {p1:.4f} | R@1: {r1:.4f} | MRR: {mrr:.4f} | "
              f"Int.Prec: {int_prec:.4f} | Int.Recall: {int_recall:.4f} | Int.F1: {int_f1:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(best_model_wts)
    print("Training completed. Best validation loss: {:.4f}".format(best_val_loss))

    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved as {model_save_path}")

    # 6. 测试集评估
    test_dataset = SRDataset(test_df, cfg.seq_len, cfg.future_horizon, cfg.reversal_alpha)
    test_loader  = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)
    test_loss, p1, r1, mrr, int_prec, int_recall, int_f1 = validate_epoch(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f} | P@1: {p1:.4f} | R@1: {r1:.4f} | MRR: {mrr:.4f} | "
          f"Int.Prec: {int_prec:.4f} | Int.Recall: {int_recall:.4f} | Int.F1: {int_f1:.4f}")

if __name__ == "__main__":
    main_training_loop()
    
    # 示例：获取最新支撑位和压力位预测
    try:
        sup_intervals, sup_probs, res_intervals, res_probs, cur_price, cur_date = \
            get_latest_prediction_with_types(cfg.csv_path)
        
        if sup_intervals is not None:
            print(f"\n当前价格: {cur_price:.2f} (日期: {cur_date})")
            
            print("\n最新支撑位区间预测:")
            print("价格区间\t\t概率")
            for (low, high), prob in zip(sup_intervals, sup_probs):
                print(f"{low:.2f}-{high:.2f}\t\t{prob:.4f}")
                
            print("\n最新压力位区间预测:")
            print("价格区间\t\t概率")
            for (low, high), prob in zip(res_intervals, res_probs):
                print(f"{low:.2f}-{high:.2f}\t\t{prob:.4f}")
        else:
            print("无法获取预测结果")
    except Exception as e:
        print(f"预测过程中出现错误: {e}")