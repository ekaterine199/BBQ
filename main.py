from dataloader import load_bbq_from_local, preprocess_bbq

raw_df = load_bbq_from_local()

if not raw_df.empty:
    clean_df = preprocess_bbq(raw_df)


clean_df.to_csv("bbq_processed.csv", index=False)

print("\n✅ success!")
print(f"Total records: {len(clean_df)}")
print(clean_df[['category_label', 'context_condition']].value_counts())