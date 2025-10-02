import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pprint import pp

import google.generativeai as genai
import matplotlib.pyplot as plt
import pandas as pd
import requests

# Import necessary libraries
## 設定 OpenAI API Key 變數
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# Access the API key
openai_api_key = os.getenv("OPENAI_API_KEY")
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

df = pd.read_csv(
    r"C:\Users\user\Desktop\期末專題\爬蟲\104_職缺\Crawler_1140718\Job_Row_Data.csv"
)


def clean_salary(s):
    df.loc[df["薪資"] == "待遇面議", "薪資"] = 50000
    s = str(s).replace(",", "").replace("元", "")  # 去掉多餘字元
    numbers = list(map(int, re.findall(r"\d+", s)))

    if "月薪" in s:
        if "以上" in s and len(numbers) >= 1:
            return numbers[0]
        elif "~" in s and len(numbers) == 2:
            return sum(numbers) // 2
        elif len(numbers) == 1:
            return numbers[0]  # 容錯
    elif "年薪" in s:
        if "以上" in s and len(numbers) >= 1:
            return numbers[0] // 12
        elif "~" in s and len(numbers) == 2:
            return sum(numbers) // 2 // 12
        elif len(numbers) == 1:
            return numbers[0] // 12  # 容錯
    elif len(numbers) == 1:
        return numbers[0]  # ✅ 新增條件：若完全沒有月薪年薪字樣但有數字，直接當月薪

    return None  # 其他情況回傳 None


if __name__ == "__main__":
    df["薪資_月薪制"] = df["薪資"].apply(clean_salary)
    df = df.drop(columns=["薪資"])
    df.to_csv("JOB_Row_Data.csv", index=False, encoding="utf-8-sig")
