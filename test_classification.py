#!/usr/bin/env python3
"""
Test script to verify the classification system works with sample posts.
"""

import os
import sys
from dotenv import load_dotenv
from identity_classifier import IdentityClassifier

def test_with_sample_posts():
    """Test classification with predefined sample posts"""
    
    # Load environment variables from .env file
    load_dotenv()
    
    # Get API key from environment variable
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("Error: Please set your OpenAI API key in the .env file")
        print("Edit the .env file and replace 'your_openai_api_key_here' with your actual API key")
        return False
    
    # Initialize classifier
    classifier = IdentityClassifier(api_key)
    
    # Load predefined labels
    try:
        data_dir = "/Users/engs2742/Identity_classifier/data"
        label_mapping_file = os.path.join(data_dir, "New_Label_Mapping0226.xlsx")
        classifier.load_predefined_labels(label_mapping_file)
    except Exception as e:
        print(f"Error loading labels: {e}")
        return False
    
    # Sample posts for testing
    sample_posts = [
        "Just finished my rounds at the hospital. Long day in the ER but we saved lives today! #medicine #doctor",
        "Teaching my kindergarten class about butterflies today. Love seeing their faces light up when they learn! #teacher #education",
        "Board meeting went well. Our Q3 numbers exceeded expectations. Time to scale the business! #CEO #entrepreneur",
        "At the gym working on my deadlifts. Training for the marathon next month. #fitness #running #athlete",
        "Spent the evening helping my kids with homework. Being a parent is the toughest but most rewarding job. #parent #family"
    ]
    
    print("Testing classification with sample posts:")
    print("=" * 60)
    
    results = []
    for i, post in enumerate(sample_posts, 1):
        print(f"\nPost {i}: {post}")
        print("-" * 40)
        
        try:
            classification = classifier.classify_post(post)
            labels = ', '.join(classification.get('applied_labels', []))
            justification = classification.get('justification', '')
            
            print(f"Applied Labels: {labels}")
            print(f"Justification: {justification}")
            
            results.append({
                'Post': post,
                'Labels': labels,
                'Justification': justification
            })
            
        except Exception as e:
            print(f"Error classifying post: {e}")
    
    print("\n" + "=" * 60)
    print("Test completed successfully!")
    
    # Save test results
    if results:
        import pandas as pd
        df = pd.DataFrame(results)
        test_output = "/Users/engs2742/Identity_classifier/results/test_results.csv"
        df.to_csv(test_output, sep='|', index=False)
        print(f"Test results saved to: {test_output}")
    
    return True

if __name__ == "__main__":
    success = test_with_sample_posts()
    if not success:
        sys.exit(1)