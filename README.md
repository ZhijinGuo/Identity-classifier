# Identity Classification System

This system uses Large Language Models (LLMs) to predict user identity/occupation categories based on their social media posts, implementing a multilabel classification approach.

## Overview

The system performs qualitative coding to classify users into multiple occupation or social group categories (e.g., doctor, parent, teacher) based on the language used in their posts. It can apply both predefined labels and identify new labels when necessary.

## Files

- `identity_classifier.py` - Main classification system implementation
- `run_classification.py` - Simple script to run the system
- `test_classification.py` - Test script with sample posts
- `examine_data.py` - Script to examine data file structures
- `.env` - Configuration file for API key and settings
- `results/` - Directory containing output files (created after running)

## Data Files Required

The system expects these files in the `data/` directory:
- `user_descriptions_with_preds.xlsx` - User IDs/names and bio-based classifications *(not included - too large)*
- `tweets_data_original_copy.xlsx` - All posts from users *(not included - too large)*
- `New_Label_Mapping0226.xlsx` - Predefined occupation and social group labels ✅
- `NEW_Coded_Bios_and_Labels0229.xlsx` - 2000 manually coded bios for validation ✅

**Note**: The two large data files (>100MB) are excluded due to GitHub size limits. You'll need to provide your own tweet and user data files in the same format.

## Setup

1. Install required packages:
```bash
pip3 install pandas openpyxl openai tqdm python-dotenv
```

2. Set your OpenAI API key in the `.env` file:
   - Open the `.env` file in the project directory
   - Replace `your_openai_api_key_here` with your actual OpenAI API key
   - Optionally configure the model and sample size

## Usage

### Quick Start
```bash
python3 run_classification.py
```

### Custom Usage
```python
from identity_classifier import IdentityClassifier
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Initialize with API key from .env file
classifier = IdentityClassifier(api_key=os.getenv('OPENAI_API_KEY'))

# Load predefined labels
classifier.load_predefined_labels("data/New_Label_Mapping0226.xlsx")

# Load and filter data
users_df, tweets_df = classifier.load_user_data(
    "data/user_descriptions_with_preds.xlsx",
    "data/tweets_data_original_copy.xlsx"
)

# Process tweets (specify sample_size for testing)
results = classifier.process_tweets(tweets_df, sample_size=100)

# Save results
classifier.save_results("results/output.csv")
```

## Output Format

Results are saved in the `results/` directory as CSV files containing:
- `User_ID` - User identifier from filtered list
- `Username` - User's screen name  
- `User_Posts` - Combined user posts
- `Predicted_Labels` - Comma-separated list of assigned categories
- `Manual_Labels` - Ground truth labels for validation
- `Reasoning` - Brief explanation of why each label was applied

Output files:
- `results/classification_results.csv` - Main classification results
- `results/test_results.csv` - Test results from sample posts

## Classification Rules

The system uses a conservative, high-confidence approach:

1. **Maximum 3 labels**: Output only the most confident predictions
2. **Clear evidence required**: Only apply labels with direct textual evidence  
3. **Language-based**: Focus on what the text explicitly implies, not external facts
4. **Conservative approach**: Avoid speculation or weak inferences
5. **Quality over quantity**: Fewer confident labels are better than many uncertain ones
6. **Mandatory output**: Must provide at least 1 label (no "Cannot determine")
7. **New categories**: Propose new labels when predefined ones don't strongly fit

## Predefined Labels

The system uses 54 predefined categories including:
- Activist
- Advocate  
- Athlete
- Business organisation
- Business professional
- [and 49 more categories from the mapping file]

## Evaluation Metrics

The system calculates several multilabel classification metrics:

1. **Exact Match Accuracy**: Percentage of users where predicted labels exactly match manual labels
2. **Average Precision**: For each user, fraction of predicted labels that are correct
3. **Average Recall**: For each user, fraction of true labels that were predicted  
4. **Average F1 Score**: Harmonic mean of precision and recall

### Metric Calculation Example:
- Manual Labels: `{scientist, researcher}`
- Predicted Labels: `{scientist, doctor}`
- Precision: 1/2 = 0.50 (1 correct out of 2 predicted)
- Recall: 1/2 = 0.50 (1 correct out of 2 true)
- F1: 2*(0.5*0.5)/(0.5+0.5) = 0.50

## Validation

The system compares results against manually coded data from `NEW_Coded_Bios_and_Labels0229.xlsx` with 2000 manually labeled users to check consistency and accuracy.

## Performance and Timing

The system processes users (not individual tweets) by aggregating up to 5 posts per user for classification.

### Estimated Processing Times

| Sample Size | Users Processed | Estimated Time | API Calls |
|-------------|-----------------|----------------|-----------|
| 20 tweets   | ~11 users      | 30 seconds     | ~11       |
| 50 tweets   | ~25 users      | 1 minute       | ~25       |
| 100 tweets  | ~40 users      | 2 minutes      | ~40       |
| 200 tweets  | 52 users       | 2.5 minutes    | 52        |
| 500 tweets  | ~120 users     | 6 minutes      | ~120      |
| 1000 tweets | ~200 users     | 12 minutes     | ~200      |

*Note: Times may vary based on API response time and model used. Using GPT-4 will be slower than GPT-3.5-turbo.*

### Current Performance Results

**Experiment Configuration:**
- Model: GPT-4.1
- Sample Size: 200 tweets (52 users)
- Conservative prompt with max 3 labels
- No "Cannot determine" option

**Classification Metrics:**
- **Exact Match Accuracy**: 0.096 (9.6% - 5 out of 52 users)
- **Average Precision**: 0.183 (18.3%)
- **Average Recall**: 0.138 (13.8%)
- **Average F1 Score**: 0.151 (15.1%)

### Performance Analysis

The system achieves balanced precision-recall performance with conservative, high-confidence predictions:

- **Exact matches**: 5 users correctly classified (9.6% accuracy)
- **Precision**: 18.3% of predicted labels are correct 
- **Recall**: 13.8% of true labels are found
- **Quality over quantity**: System prioritizes confident predictions over comprehensive coverage

**Sample successful classifications:**
- Scientific users: Correctly identified researchers, scientists, and health professionals
- Policy experts: Identified policy professionals and government officials  
- Advocates: Recognized users promoting specific causes
- Media practitioners: Identified users involved in media/journalism

## Rate Limiting

The system includes built-in rate limiting (0.1 second delays) to respect OpenAI API limits. Adjust the delay in `classify_post()` method if needed.

## Error Handling

- Retries failed API calls up to 3 times
- Handles JSON parsing errors
- Skips very short posts and retweets without original content
- Logs errors in justification field when classification fails

## Customization

- Modify `SAMPLE_SIZE` in `.env` file to process more/fewer tweets
- Adjust `OPENAI_MODEL` parameter to use different OpenAI models (default: gpt-3.5-turbo)
- Update `temperature` setting for more/less creative classifications
- Customize the classification prompt in `create_classification_prompt()`
