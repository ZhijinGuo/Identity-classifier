#!/usr/bin/env python3
"""
Simple script to run the identity classification system.
Set your OpenAI API key as an environment variable: export OPENAI_API_KEY=your_key_here
"""

import os
import sys
from dotenv import load_dotenv
from identity_classifier import IdentityClassifier

def main():
    # Load environment variables from .env file
    load_dotenv()
    
    # Get API key from environment variable
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("Error: Please set your OpenAI API key in the .env file")
        print("Edit the .env file and replace 'your_openai_api_key_here' with your actual API key")
        sys.exit(1)
        
    # Get optional configuration from environment
    model = os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo')
    sample_size = int(os.getenv('SAMPLE_SIZE', '20'))
    
    # Initialize classifier
    classifier = IdentityClassifier(api_key, model)
    
    # File paths
    data_dir = "/Users/engs2742/Identity_classifier/data"
    label_mapping_file = os.path.join(data_dir, "New_Label_Mapping0226.xlsx")
    user_file = os.path.join(data_dir, "user_descriptions_with_preds.xlsx")
    tweets_file = os.path.join(data_dir, "tweets_data_original_copy.xlsx")
    manual_coded_file = os.path.join(data_dir, "NEW_Coded_Bios_and_Labels0229.xlsx")
    
    try:
        # Load predefined labels
        classifier.load_predefined_labels(label_mapping_file)
        
        # Load and filter data
        users_df, tweets_df = classifier.load_user_data(user_file, tweets_file)
        
        # Process tweets with configured sample size
        print(f"Processing sample of {sample_size} tweets for testing...")
        
        # Process tweets
        results = classifier.process_tweets(tweets_df, sample_size=sample_size)
        
        # Save results with metrics
        output_file = "/Users/engs2742/Identity_classifier/results/classification_results.csv"
        classifier.save_results_with_metrics(output_file, manual_coded_file)
        
        print("Classification complete!")
        print(f"Results saved to: {output_file}")
        
    except Exception as e:
        print(f"Error during classification: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()