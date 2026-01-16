import os
import sys
# 設定輸出編碼為 UTF-8，解決 Windows 終端機編碼問題
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import pandas as pd
import google.generativeai as genai
from supabase import create_client
from dotenv import load_dotenv

# 1. 載入環境變數
load_dotenv()

# 2. 初始化 Gemini 與 Supabase 連線
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
supabase = create_client(
    os.getenv("SUPABASE_URL"), 
    os.getenv("SUPABASE_KEY")
)

def ingest_data(file_path):
    # 讀取 CSV (假設您的欄位名稱是 'question' 和 'answer'，或是單一 'text')
    # 這裡示範將 'text' 欄位內容向量化
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"❌ 讀取 CSV 失敗: {e}")
        return

    print(f"🚀 開始處理 {len(df)} 筆語料...")
#---------------------------------------------------
# 將資料存入 Supabase
#---------------------------------------------------
    for index, row in df.iterrows():
        # 1. 取得 CSV 欄位內容
        no = row['no']
        question = row['question']
        answer = row['answer']

        # 2. 組合要存入資料庫的完整內容 (讓 AI 有完整的 Q&A 背景資訊)
        full_content = f"問題：{question}\n回答：{answer}"

        try:
            # 3. 產生向量 (建議針對 'question' 產生向量，這樣搜尋時最精準)
            result = genai.embed_content(
                model="models/text-embedding-004",
                content=question, # 使用問題來計算向量
                task_type="retrieval_document"
            )
            embedding = result['embedding']

            # 4. 準備存入 Supabase 的資料
            data = {
                "content": full_content,  # 存入組合後的 Q&A
                "embedding": embedding,
                "metadata": {
                    "no": int(no),        # 存入編號
                    "source": file_path
                }
            }
            
            supabase.table("documents").insert(data).execute()
            print(f"✅ 已完成第 {no} 筆資料 (ID: {index+1})")

        except Exception as e:
            print(f"⚠️ 第 {no} 筆處理失敗: {e}")

    print("\n✨ 恭喜！所有語料已成功存入 Supabase。")

if __name__ == "__main__":
    # 請確保檔案名稱與路徑正確
    ingest_data("QA.csv")