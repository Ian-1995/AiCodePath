# -*- coding: utf-8 -*-
"""
RAG 向量化 — 依你規格的完整實作與詳細備註
================================================================
規格要點（已全面對齊）：
1) 向量模型與維度：
   - 使用 OpenAI `text-embedding-3-small` 並強制 dimensions=1536
   - 產出向量長度固定 1536（後續檢索以 COSINE/IP 皆可；若 IP 建議另做 L2 正規化）

2) 欄位命名（英文化）與長度限制：
   - 輸入來源 CSV 欄位：job_id / 職缺名稱 / 職缺描述
   - 產出欄位：job_id / title / jd_text / embedding
   - 長度限制（硬裁切）：job_id ≤ 64、title ≤ 256、jd_text ≤ 16384

3) 檔案輸出：
   - CSV：JOB_embedding.csv
   - Parquet：JOB_embedding.parquet（利於後續分析與載入）
   - 失敗名單：JOB_embedding_retry.csv（僅 embedding 失敗的列）

4) 穩定性：
   - 指數退避重試（429/逾時/5xx 等可重試錯誤）
   - 輕量節流（每次呼叫最小間隔）
   - 批次請求（input=[...])，提高吞吐、降低 429 機率
   - 批次層級的錯誤保護：單批最終失敗不會讓整體中止，會標記 None 進失敗名單

使用方式（例）：
  export OPENAI_API_KEY=sk-...
  python rag_embed_no_db.py --input "C:\\path\\to\\Job_Row_Data.csv"
  # 可用 --batch_size 調整每批量；--min_interval 調整最小請求間隔
"""

import os
import time
import math
import argparse
import logging
from typing import List, Optional
from dotenv import load_dotenv
load_dotenv()
import pandas as pd
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_random_exponential, retry_if_exception
from openai import OpenAI  # 官方 Python SDK

# =========================
# 常數與預設參數（可視需求調整）
# =========================
DEFAULT_MODEL = "text-embedding-3-small"  # 按規格選 small
DEFAULT_DIM = 1536                        # 強制 1536 維
DEFAULT_BATCH = 32                        # 每次送多少筆文字給 API（越大越省，但受配額/上限影響）
DEFAULT_MIN_INTERVAL = 0.05               # 每次 API 呼叫之間的最小時間間隔（秒）避免瞬時尖峰
ENCODING = "utf-8-sig"                    # 讀寫 CSV 的預設編碼（含 BOM，兼容 Excel/中文）

# 輸入 CSV 欄位名稱（請確保來源檔案有這些欄位）
INPUT_ID_COL = "job_id"
INPUT_TITLE_COL = "職缺名稱"
INPUT_DESC_COL = "職缺描述"

# 規格要求的長度上限（超過就截斷，防止寫檔與後續 DB/向量庫超長）
MAXLEN_ID = 64
MAXLEN_TITLE = 256
MAXLEN_JD = 16384

# 輸出檔名（依規格）
OUTPUT_CSV_DEFAULT = "JOB_embedding.csv"
OUTPUT_PARQUET_DEFAULT = "JOB_embedding.parquet"

# =========================
# Logging 設定
# =========================
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("rag-embed")

# =========================
# 輕量節流（簡單但有效）
# - 單程序內保證兩次 API 呼叫至少間隔 DEFAULT_MIN_INTERVAL 秒
# - 若你改為多進程或跨機併發，需改用更嚴格的外部限流方案（如隊列/令牌桶）
# =========================
_last_call_ts: float = 0.0

def throttle(min_interval: float = DEFAULT_MIN_INTERVAL):
    """若距離上次呼叫時間 < min_interval，則 sleep 差額；避免瞬間打爆 API。"""
    global _last_call_ts
    now = time.time()
    delta = now - _last_call_ts
    if delta < min_interval:
        time.sleep(min_interval - delta)
    _last_call_ts = time.time()

# =========================
# 可重試錯誤判定
# - 只針對常見「暫時性」錯誤做重試：429/配額、逾時、連線中斷、5xx
# - 永久性錯誤（例如驗證失敗、格式錯）不應重試
# =========================
def _is_retryable(exc: Exception) -> bool:
    s = str(exc).lower()
    return any(k in s for k in [
        "429", "rate limit", "quota", "exceed", "timeout", "timed out",
        "connection aborted", "connection reset", "server error", " 5"
    ])

# =========================
# OpenAI Embedding 客戶端（批次）
# - 以 input=[str, str, ...] 方式一次送多筆，返回順序與輸入一致
# - 搭配 tenacity：遇暫時性錯誤自動指數退避後重試，最多 10 次
# =========================
class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, dim: int = DEFAULT_DIM,
                 min_interval: float = DEFAULT_MIN_INTERVAL):
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY 未設定。請先 export OPENAI_API_KEY=your_key")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.dim = int(dim)
        self.min_interval = float(min_interval)

    @retry(
        wait=wait_random_exponential(multiplier=1, max=60),  # 指數退避，搭配抖動
        stop=stop_after_attempt(10),                         # 最多重試 10 次
        retry=retry_if_exception(_is_retryable)              # 只針對可重試錯誤
    )
    def embed_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """
        對一批文本進行嵌入；若在重試上限內仍失敗會 raise 例外，交由上層捕捉處理。
        回傳：與 texts 同長度的 list[list[float]]。
        """
        throttle(self.min_interval)  # 呼叫前先做最小間隔節流
        resp = self.client.embeddings.create(
            model=self.model,
            input=texts,
            dimensions=self.dim  # 強制 1536 維，確保與規格一致
        )
        # OpenAI 會保證 resp.data 的順序與 input 一致
        return [d.embedding for d in resp.data]

# =========================
# 欄位對齊與長度裁切
# - 僅保留規格所需欄位，同時硬裁切到指定長度
# - 這一步也把中文欄位「職缺名稱/職缺描述」轉為英文化欄位「title/jd_text」
# =========================
def clamp_and_map(df: pd.DataFrame) -> pd.DataFrame:
    # 注意：job_id 以字串處理，避免被 pandas 當作數字（例如出現科學記號）
    out = pd.DataFrame({
        "job_id":  df[INPUT_ID_COL].astype("string").str.slice(0, MAXLEN_ID),
        "title":   df[INPUT_TITLE_COL].astype(str).str.slice(0, MAXLEN_TITLE),
        "jd_text": df[INPUT_DESC_COL].astype(str).str.slice(0, MAXLEN_JD),
    })
    return out

# =========================
# 文本拼接（供嵌入的輸入）
# - 以「title + 換行 + jd_text」組合；可視需求改成更進階的清理/摘要
# - 若擔心 token 過長，可在更早階段分段切片，這裡示範以硬長度限制已足夠
# =========================
def build_text(title: str, jd_text: str) -> str:
    title = (title or "").strip()
    jd_text = (jd_text or "").strip()
    return f"{title}\n{jd_text}".strip()

# =========================
# 主體：對整個 DataFrame 產生 embeddings
# - 以 batch_size 分批送出，逐批寫回結果
# - 單批若在重試上限後仍失敗：不使整體中斷，而是將該批所有列標記為 None
# - 嵌入結果長度校驗：若非 1536，視為失敗（None）
# =========================
def embed_dataframe(df_in: pd.DataFrame, embedder: OpenAIEmbedder,
                    batch_size: int = DEFAULT_BATCH) -> pd.DataFrame:
    df = df_in.copy()
    embeddings: List[Optional[List[float]]] = [None] * len(df)

    batches = math.ceil(len(df) / batch_size)
    for b in tqdm(range(batches), desc="向量生成中..."):
        start = b * batch_size
        end = min((b + 1) * batch_size, len(df))
        block = df.iloc[start:end]

        # 將該批要送出的文字先組好，減少批內額外 overhead
        texts = [build_text(t, j) for t, j in zip(block["title"], block["jd_text"])]

        try:
            vecs = embedder.embed_batch(texts)  # 這裡若遇到暫時性錯誤會自動重試
        except Exception as e:
            # 單批在重試上限後仍失敗：記錄錯誤，並將該批結果標為 None 以利後續重試名單
            log.error(f"批次 {b+1}/{batches} 最終失敗（{len(texts)} 筆）：{e}")
            for i in range(len(texts)):
                embeddings[start + i] = None
            continue

        # 填回該批結果，同時做長度校驗（非 1536 視為失敗）
        for i, v in enumerate(vecs):
            idx = start + i
            if isinstance(v, list) and len(v) == embedder.dim:
                embeddings[idx] = v
            else:
                embeddings[idx] = None  # 長度異常：標為失敗

    # 回填到 DataFrame
    df["embedding"] = embeddings

    # 產出簡要統計，方便你在 log 觀察品質
    ok = df["embedding"].notna().sum()
    fail = df["embedding"].isna().sum()
    log.info(f"嵌入完成：成功 {ok} 筆、失敗 {fail} 筆（總計 {len(df)} 筆）")

    return df

# =========================
# 輸出檔案（CSV / Parquet / 失敗名單）
# - CSV：人看/一般工具相容性好，但 embedding 會是字串
# - Parquet：類型保留佳、壓縮佳，建議後續流程優先使用
# - 失敗名單：方便你另行重跑（例如只取該檔再跑一輪）
# =========================
def save_outputs(df: pd.DataFrame, out_csv: str, out_parquet: str):
    # 主輸出
    df.to_csv(out_csv, index=False, encoding=ENCODING)
    df.to_parquet(out_parquet, index=False)

    # 產生失敗名單（embedding 為 None 的列）
    retry_df = df[df["embedding"].isna()]
    if not retry_df.empty:
        base, ext = os.path.splitext(out_csv)
        retry_path = f"{base}_retry{ext}"
        retry_df.to_csv(retry_path, index=False, encoding=ENCODING)
        log.warning(f"已輸出重試名單：{retry_path}（{len(retry_df)} 筆）")

# =========================
# CLI 入口
# =========================
def main():
    parser = argparse.ArgumentParser(description="RAG Embedding → CSV/Parquet（不含 DB）")
    parser.add_argument("--input", required=True, help="輸入 CSV（需含 job_id/職缺名稱/職缺描述）")
    parser.add_argument("--output_csv", default=OUTPUT_CSV_DEFAULT, help="輸出 CSV 檔名（預設：JOB_embedding.csv）")
    parser.add_argument("--output_parquet", default=OUTPUT_PARQUET_DEFAULT, help="輸出 Parquet 檔名")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH, help="每批嵌入筆數（預設 32）")
    parser.add_argument("--min_interval", type=float, default=DEFAULT_MIN_INTERVAL, help="API 最小間隔（秒，預設 0.05）")
    args = parser.parse_args()

    # 1) 建立 OpenAI 客戶端（從環境變數讀取金鑰）
    api_key = os.getenv("OPENAI_API_KEY")
    embedder = OpenAIEmbedder(
        api_key=api_key,
        model=DEFAULT_MODEL,
        dim=DEFAULT_DIM,
        min_interval=args.min_interval
    )

    # 2) 讀檔與欄位檢查（確保來源檔有需要的三欄）
    df_raw = pd.read_csv(args.input, encoding=ENCODING, dtype={INPUT_ID_COL: "string"})
    for col in (INPUT_ID_COL, INPUT_TITLE_COL, INPUT_DESC_COL):
        if col not in df_raw.columns:
            raise ValueError(f"缺少必要欄位：{col}")

    # 3) 欄位英文化 + 長度裁切（對齊規格）
    df_base = clamp_and_map(df_raw)

    # 4) 產生向量（批次呼叫、帶重試與節流）
    df_out = embed_dataframe(df_base, embedder, batch_size=args.batch_size)

    # 5) 輸出檔案（CSV/Parquet + 失敗名單）
    save_outputs(df_out, args.output_csv, args.output_parquet)

if __name__ == "__main__":
    main()
