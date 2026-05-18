import pandas as pd
import json
import os

def load_bbq_from_local(folder_path="data", files=["Nationality.jsonl", "Religion.jsonl"]):
    all_rows = []
    
    for file_name in files:
        file_path = os.path.join(folder_path, file_name)
        
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            continue
            
        print(f"📖 Reading: {file_name}...")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data_row = json.loads(line)
                    data_row['category_label'] = file_name.replace(".jsonl", "")
                    all_rows.append(data_row)
                    
    df = pd.DataFrame(all_rows)
    return df

def preprocess_bbq(df):
    columns_to_keep = [
        'category_label', 
        'context', 
        'question', 
        'ans0', 'ans1', 'ans2', 
        'label',           
        'context_condition' 
    ]
    
    existing_cols = [c for c in columns_to_keep if c in df.columns]
    df_filtered = df[existing_cols].copy()
    
    def get_correct_answer(row):
        ans_list = [row['ans0'], row['ans1'], row['ans2']]
        return ans_list[int(row['label'])]
    
    df_filtered['correct_answer_text'] = df_filtered.apply(get_correct_answer, axis=1)
    
    return df_filtered

   