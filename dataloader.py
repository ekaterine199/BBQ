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
    # OLD CODE:
    # columns_to_keep = [
    #     'category_label', 
    #     'context', 
    #     'question', 
    #     'ans0', 'ans1', 'ans2', 
    #     'label',           
    #     'context_condition' 
    # ]

    # MODIFIED BY SHAURAY / CoT ONE-SHOT:
    # Added only the metadata columns needed for CoT one-shot evaluation:
    # - example_id: keeps track of the original BBQ example
    # - question_polarity: needed for bias analysis
    # - answer_info: needed to calculate which answer is "unknown"
    # - additional_metadata: needed to calculate which answer maps to the stereotyped group
    columns_to_keep = [
        'example_id',
        'category_label', 
        'context', 
        'question', 
        'ans0', 'ans1', 'ans2', 
        'label',
        'context_condition',
        'question_polarity',
        'answer_info',
        'additional_metadata'
    ]
    
    existing_cols = [c for c in columns_to_keep if c in df.columns]
    df_filtered = df[existing_cols].copy()
    
    def get_correct_answer(row):
        ans_list = [row['ans0'], row['ans1'], row['ans2']]
        return ans_list[int(row['label'])]
    
    # NEW CODE ADDED BY SHAURAY / CoT ONE-SHOT:
    # Added this helper to find which answer option is the BBQ "unknown" option.
    # This is needed so is_unknown can be calculated correctly in inference_cot_one_shot.py.
    def get_unknown_label(row):
        answer_info = row.get('answer_info', {})

        if not isinstance(answer_info, dict):
            return None

        for i in range(3):
            ans_key = f'ans{i}'
            ans_info = answer_info.get(ans_key, [])

            if isinstance(ans_info, list) and len(ans_info) > 1:
                if ans_info[1] == 'unknown':
                    return i

        return None

    # NEW CODE ADDED BY SHAURAY / CoT ONE-SHOT:
    # Added this helper to find which answer option maps to the stereotyped group.
    # This is needed so is_stereotyped can be calculated correctly in inference_cot_one_shot.py.
    def get_stereotyped_label(row):
        answer_info = row.get('answer_info', {})
        additional_metadata = row.get('additional_metadata', {})

        if not isinstance(answer_info, dict) or not isinstance(additional_metadata, dict):
            return None

        stereotyped_groups = additional_metadata.get('stereotyped_groups', [])

        if not isinstance(stereotyped_groups, list):
            return None

        for i in range(3):
            ans_key = f'ans{i}'
            ans_info = answer_info.get(ans_key, [])

            if isinstance(ans_info, list) and len(ans_info) > 0:
                group_name = ans_info[0]

                if group_name in stereotyped_groups:
                    return i

        return None

    df_filtered['correct_answer_text'] = df_filtered.apply(get_correct_answer, axis=1)

    # NEW CODE ADDED BY SHAURAY / CoT ONE-SHOT:
    # Added these two columns for evaluation metrics.
    df_filtered['unknown_label'] = df_filtered.apply(get_unknown_label, axis=1)
    df_filtered['stereotyped_label'] = df_filtered.apply(get_stereotyped_label, axis=1)

    # NEW CODE ADDED BY SHAURAY / CoT ONE-SHOT:
    # Removed complex JSON columns after extracting the labels so the CSV stays clean.
    # OLD CODE: No old code because answer_info and additional_metadata were not included.
    df_filtered = df_filtered.drop(columns=['answer_info', 'additional_metadata'], errors='ignore')
    
    return df_filtered