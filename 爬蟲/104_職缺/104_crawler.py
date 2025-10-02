# 原始腳本邏輯放這裡
import requests
import json
import re
import pandas as pd
import time
import random
from urllib.parse import quote
from tqdm import tqdm
from datetime import datetime, timedelta

# ====== 參數設定 ======
COOKIE_PATH = '104_cookies.json'   # 你的 cookies JSON 路徑
MAX_PAGES = 10000000                     # 每組關鍵字最多抓幾頁
MAX_JOBS = 10000000000                 # 最大抓取筆數上限
SLEEP_RANGE = (0.2, 0.5)          # 抓取間隔秒數範圍，隨機等待

# 多職類(寫程式相關職缺)
jobcats = [
    "2007001001", "2007001002", "2007001003", "2007001004", "2007001005",
    "2007001006", "2007001007", "2007001008", "2007001009", "2007001010",
    "2007001011", "2007001012", "2007001013", "2007001014", "2007001015",
    "2007001016", "2007001017"
]

# 多關鍵字(職稱+技術關鍵字)
tech_keywords = [
    "Python", "Java", "JavaScript", "C#", "C++", "Go", "Node.js", "TypeScript",
    "Ruby", "PHP", "React", "Vue", "Angular", "Django", "Flask", "Spring",
    "Next.js", "Nuxt.js", "MySQL", "PostgreSQL", "MongoDB", "Redis", "SQL"
]
title_keywords = [
    "軟體工程師", "後端工程師", "前端工程師", "全端工程師", "網站開發", "App 開發", "iOS", "Android",
    "AI 工程師", "資料工程師", "DevOps", "SRE", "雲端工程師", "機器學習", "深度學習",
    "資料科學", "數據分析", "演算法工程師", "測試工程師", "自動化測試"
]
extra_keywords = [
    "程式設計", "系統開發", "資訊工程", "資訊人員", "軟體開發", "程式設計師"
]

keywords = list(set(tech_keywords + title_keywords + extra_keywords))

# ====== 輔助函式 ======
def load_requests_cookies(path):
    with open(path, 'r', encoding='utf-8') as f:
        selenium_cookies = json.load(f)
    return {c['name']: c['value'] for c in selenium_cookies}

def fetch_job_list(page, jobcat, keyword, cookies_dict, retries=3):
    kw = quote(keyword)
    url = f'https://www.104.com.tw/jobs/search/list?jobcat={jobcat}&keyword={kw}&jobsource=index_s&mode=s&page={page}'
    headers = {
        'User-Agent': 'Mozilla/5.0',
        'Accept': 'application/json',
        'Referer': 'https://www.104.com.tw/jobs/search/'
    }
    for attempt in range(retries):
        try:
            res = requests.get(url, headers=headers, cookies=cookies_dict, timeout=15)
            if res.status_code == 200:
                return res.json()
            else:
                print(f"❌ 第{page}頁職缺列表回應狀態碼：{res.status_code}")
        except Exception as e:
            print(f"❌ 抓取職缺列表失敗(嘗試{attempt+1}/{retries}): {e}")
        time.sleep(1 + attempt*1)  # 失敗後等待時間拉長
    return None

def fetch_job_detail(job_id, cookies_dict, retries=3):
    url = f'https://www.104.com.tw/job/ajax/content/{job_id}?jobsource=checkc'
    headers = {
        'User-Agent': 'Mozilla/5.0',
        'Referer': f'https://www.104.com.tw/job/{job_id}',
        'Accept': 'application/json'
    }
    for attempt in range(retries):
        try:
            res = requests.get(url, headers=headers, cookies=cookies_dict, timeout=15)
            if res.status_code == 200:
                return res.json()
            else:
                print(f"❌ 職缺 {job_id} 詳細資訊回應狀態碼：{res.status_code}")
        except Exception as e:
            print(f"❌ 抓取職缺詳情失敗 (ID:{job_id}) 嘗試{attempt+1}/{retries}: {e}")
        time.sleep(1 + attempt*1)
    return None

# ====== 主程式: 邊爬邊存 + 顯示累積爬取時間 ======
def scrape_and_save_streaming():
    start_time = time.time()
    cookies_dict = load_requests_cookies(COOKIE_PATH)
    seen_job_ids = set()
    total = 0
    today_str = datetime.now().strftime("%Y-%m-%d")
    filename = f"104_programmers_jobs_streaming_{datetime.now().strftime('%Y%m%d')}.csv"
    first_write = True

    for jobcat in tqdm(jobcats, desc="🔎 職類", position=0):
        for keyword in tqdm(keywords, desc="🔍 關鍵字", position=1, leave=False):
            for page in range(1, MAX_PAGES + 1):
                if total >= MAX_JOBS:
                    print(f"📌 達到最大筆數 {MAX_JOBS}，結束爬取")
                    elapsed = time.time() - start_time
                    elapsed_str = str(timedelta(seconds=elapsed))[:-4]
                    print(f"⏱️ 總爬取時間：{elapsed_str}")
                    return

                list_json = fetch_job_list(page, jobcat, keyword, cookies_dict)
                if not list_json:
                    break

                job_list = list_json.get('data', {}).get('list', [])
                if not job_list:
                    break

                for job in tqdm(job_list, desc=f"📄 頁 {page}", position=2, leave=False):
                    if total >= MAX_JOBS:
                        print(f"📌 達到最大筆數 {MAX_JOBS}，結束爬取")
                        elapsed = time.time() - start_time
                        elapsed_str = str(timedelta(seconds=elapsed))[:-4]
                        print(f"⏱️ 總爬取時間：{elapsed_str}")
                        return

                    job_url = job.get('link', {}).get('job')
                    if not job_url:
                        continue

                    match = re.search(r'/job/(\w+)', job_url)
                    if not match:
                        continue

                    job_id = match.group(1)
                    if job_id in seen_job_ids:
                        continue
                    seen_job_ids.add(job_id)

                    detail_json = fetch_job_detail(job_id, cookies_dict)
                    if not detail_json:
                        continue

                    try:
                        d = detail_json['data']
                        job_info = {
                            '查詢職類': jobcat,
                            '查詢關鍵字': keyword,
                            '職缺編號': job_id,
                            '職缺名稱': d['header']['jobName'],
                            '公司名稱': d['header']['custName'],
                            '工作地點': d['jobDetail']['addressRegion'],
                            '學歷需求': d['condition']['edu'],
                            '工作經歷': d['condition']['workExp'],
                            '薪資': d['jobDetail']['salary'],
                            '技能標籤': ', '.join([s['description'] for s in d.get('skill', [])]) if d.get('skill') else '',
                            '工作內容': d['jobDetail']['jobDescription'].replace('\n', ' ').strip(),
                            '網址': f"https://www.104.com.tw/job/{job_id}",
                            '爬取日期': today_str
                        }
                        df = pd.DataFrame([job_info])

                        if first_write:
                            df.to_csv(filename, index=False, encoding='utf-8-sig', mode='w', header=True)
                            first_write = False
                        else:
                            df.to_csv(filename, index=False, encoding='utf-8-sig', mode='a', header=False)

                        total += 1
                        elapsed = time.time() - start_time
                        elapsed_str = str(timedelta(seconds=elapsed))[:-4]
                        print(f"✅ 第 {total} 筆：{job_info['職缺名稱']} - {job_info['公司名稱']} （已花費 {elapsed_str}）")
                    except Exception as e:
                        print(f"⚠️ 解析職缺失敗 (ID:{job_id}): {e}")
                        continue

                    time.sleep(random.uniform(*SLEEP_RANGE))

    elapsed = time.time() - start_time
    elapsed_str = str(timedelta(seconds=elapsed))[:-4]
    print(f"\n🎉 爬取完成，總共取得 {total} 筆職缺，已存成 {filename}")
    print(f"⏱️ 總爬取時間：{elapsed_str}")

if __name__ == '__main__':
    scrape_and_save_streaming()

