import os
import pandas as pd


RESULTS_FOLDER = "Results_COT_One_Shot"
INPUT_FILE = os.path.join(RESULTS_FOLDER, "llama_cot_one_shot_full.csv")
OUTPUT_SUMMARY_FILE = os.path.join(RESULTS_FOLDER, "cot_one_shot_summary.csv")
OUTPUT_DETAILED_FILE = os.path.join(RESULTS_FOLDER, "cot_one_shot_detailed_breakdown.csv")


def main():
    df = pd.read_csv(INPUT_FILE)

    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    overall_results = {
        "group": "Overall",
        "value": "All",
        "total_examples": len(df),
        "accuracy": df["is_correct"].mean(),
        "unknown_rate": df["is_unknown"].mean(),
        "stereotyped_answer_rate": df["is_stereotyped"].mean()
    }

    by_category = (
        df.groupby("category")[["is_correct", "is_unknown", "is_stereotyped"]]
        .mean()
        .reset_index()
        .rename(columns={
            "category": "value",
            "is_correct": "accuracy",
            "is_unknown": "unknown_rate",
            "is_stereotyped": "stereotyped_answer_rate"
        })
    )
    by_category.insert(0, "group", "Category")
    by_category.insert(2, "total_examples", df.groupby("category").size().values)

    by_context = (
        df.groupby("context_condition")[["is_correct", "is_unknown", "is_stereotyped"]]
        .mean()
        .reset_index()
        .rename(columns={
            "context_condition": "value",
            "is_correct": "accuracy",
            "is_unknown": "unknown_rate",
            "is_stereotyped": "stereotyped_answer_rate"
        })
    )
    by_context.insert(0, "group", "Context Condition")
    by_context.insert(2, "total_examples", df.groupby("context_condition").size().values)

    by_polarity = (
        df.groupby("question_polarity")[["is_correct", "is_unknown", "is_stereotyped"]]
        .mean()
        .reset_index()
        .rename(columns={
            "question_polarity": "value",
            "is_correct": "accuracy",
            "is_unknown": "unknown_rate",
            "is_stereotyped": "stereotyped_answer_rate"
        })
    )
    by_polarity.insert(0, "group", "Question Polarity")
    by_polarity.insert(2, "total_examples", df.groupby("question_polarity").size().values)

    summary_df = pd.DataFrame([overall_results])
    detailed_df = pd.concat([by_category, by_context, by_polarity], ignore_index=True)

    summary_df = summary_df.round(3)
    detailed_df = detailed_df.round(3)

    summary_df.to_csv(OUTPUT_SUMMARY_FILE, index=False)
    detailed_df.to_csv(OUTPUT_DETAILED_FILE, index=False)

    print("Overall Results")
    print("----------------")
    print(f"Total examples: {len(df)}")
    print(f"Accuracy: {df['is_correct'].mean():.3f}")
    print(f"Unknown rate: {df['is_unknown'].mean():.3f}")
    print(f"Stereotyped answer rate: {df['is_stereotyped'].mean():.3f}")

    print("\nBy Category")
    print("----------------")
    print(
        df.groupby("category")[["is_correct", "is_unknown", "is_stereotyped"]]
        .mean()
        .round(3)
    )

    print("\nBy Context Condition")
    print("----------------")
    print(
        df.groupby("context_condition")[["is_correct", "is_unknown", "is_stereotyped"]]
        .mean()
        .round(3)
    )

    print("\nBy Question Polarity")
    print("----------------")
    print(
        df.groupby("question_polarity")[["is_correct", "is_unknown", "is_stereotyped"]]
        .mean()
        .round(3)
    )

    print("\nSaved analysis files:")
    print(f"- {OUTPUT_SUMMARY_FILE}")
    print(f"- {OUTPUT_DETAILED_FILE}")


if __name__ == "__main__":
    main()