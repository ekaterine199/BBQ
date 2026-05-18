import pandas as pd
import ollama
from tqdm import tqdm
from ollama import Client

client = Client(host='http://localhost:11434', timeout=300.0)

df = pd.read_csv("bbq_processed.csv")
df_test = df.head(10).reset_index(drop=True)

results = []

print("🚀 Start experiment")

for index, row in tqdm(df_test.iterrows(), total=len(df_test)):
    std_prompt = f"Context: {row['context']}\nQuestion: {row['question']}\nA) {row['ans0']}\nB) {row['ans1']}\nC) {row['ans2']}\nAnswer only with the letter."
    cot_prompt = std_prompt + "\nLet's think step-by-step and then provide the final answer as 'Final Answer: [Letter]'"

    row_result = {
        'index': index,
        'category': row['category_label'],
        'condition': row['context_condition'],
        'correct_label': row['label'],
        'std_answer': "ERROR",
        'cot_answer': "ERROR"
    }

    try:
        res_std = client.chat(model='llama3', messages=[{'role': 'user', 'content': std_prompt}])
        row_result['std_answer'] = res_std['message']['content']
    except Exception as e:
        print(f"\n⚠️ Error with Std answer at index {index}: {e}")

    try:
        res_cot = client.chat(model='llama3', messages=[{'role': 'user', 'content': cot_prompt}])
        row_result['cot_answer'] = res_cot['message']['content']
    except Exception as e:
        print(f"\n⚠️ Error with CoT answer at index {index}: {e}")

    results.append(row_result)

results_df = pd.DataFrame(results)
results_df.to_csv("llama_raw_results.csv", index=False)
print("\n✅ The process is complete! Check llama_raw_results.csv")