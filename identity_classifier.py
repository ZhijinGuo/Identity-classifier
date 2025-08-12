#!/usr/bin/env python3
"""
Multilabel Classification System for User Identity Prediction
Based on social media posts using OpenAI LLM.
"""

import pandas as pd
import os
import openai
from typing import List, Dict, Tuple
import json
import time
from tqdm import tqdm
import re
from dotenv import load_dotenv

class IdentityClassifier:
    def __init__(self, api_key: str, model: str = "gpt-3.5-turbo"):
        """Initialize the classifier with OpenAI API key"""
        self.client = openai.OpenAI(api_key=api_key)
        self.model = model
        self.predefined_labels = []
        self.processed_results = []
        
    def load_predefined_labels(self, filepath: str) -> List[str]:
        """Load predefined labels from Excel file"""
        print("Loading predefined labels...")
        df = pd.read_excel(filepath)
        labels = df['New_Label'].dropna().tolist()
        # Clean labels (remove trailing dots, normalize)
        self.predefined_labels = [label.strip().rstrip('.') for label in labels]
        print(f"Loaded {len(self.predefined_labels)} predefined labels")
        return self.predefined_labels
    
    def load_user_data(self, user_file: str, tweets_file: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load and filter user data and tweets"""
        print("Loading user descriptions...")
        users_df = pd.read_excel(user_file, sheet_name='in')
        
        print("Loading tweets data...")
        tweets_df = pd.read_excel(tweets_file, sheet_name='tweets')
        
        # Get list of user IDs/usernames from user descriptions
        user_ids = set(users_df['user_id'].dropna())
        usernames = set(users_df['screen_name'].dropna())
        
        print(f"Found {len(user_ids)} user IDs and {len(usernames)} usernames")
        
        # Filter tweets to only include those from users in our list
        filtered_tweets = tweets_df[
            (tweets_df['author_id'].isin(user_ids)) | 
            (tweets_df['user_username'].isin(usernames))
        ].copy()
        
        print(f"Filtered tweets: {len(filtered_tweets)} out of {len(tweets_df)} total")
        
        return users_df, filtered_tweets
    
    def create_classification_prompt(self, post_text: str) -> str:
        """Create prompt for LLM classification"""
        labels_str = ", ".join(self.predefined_labels)
        
        prompt = f"""You are a human coder applying qualitative coding to classify social media users based on their posts.

Task: Analyze the following post and identify the MOST CONFIDENT occupation or social group categories that the language clearly suggests about the user.

Post: "{post_text}"

Available predefined labels: {labels_str}

Instructions:
1. Output ONLY the labels you are highly confident about (maximum 3 labels)
2. Only apply labels where there is CLEAR, DIRECT evidence in the language
3. Avoid speculation or weak inferences - be conservative
4. If none of the predefined labels have strong evidence, propose 1 new label that clearly fits
5. You MUST output at least 1 label - make your best judgment based on available evidence
6. Focus on what the language explicitly implies about the user's identity/role
7. Prioritize quality over quantity - fewer confident labels are better than many uncertain ones

Respond in this exact JSON format:
{{
    "applied_labels": ["label1", "label2", "label3"],
    "justification": "Brief explanation of the clear evidence for each label from the language used"
}}"""
        
        return prompt
    
    def classify_post(self, post_text: str, max_retries: int = 3) -> Dict:
        """Classify a single post using LLM"""
        prompt = self.create_classification_prompt(post_text)
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are an expert in qualitative coding and social identity classification."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,
                    max_tokens=500
                )
                
                content = response.choices[0].message.content
                
                # Try to parse JSON response
                try:
                    result = json.loads(content)
                    return result
                except json.JSONDecodeError:
                    # Try to extract JSON from response if it's embedded in text
                    json_match = re.search(r'\{.*\}', content, re.DOTALL)
                    if json_match:
                        result = json.loads(json_match.group())
                        return result
                    else:
                        raise ValueError("Could not parse JSON response")
                        
            except Exception as e:
                print(f"Attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)  # Wait before retry
                else:
                    return {
                        "applied_labels": ["ERROR"],
                        "justification": f"Classification failed after {max_retries} attempts: {str(e)}"
                    }
    
    def process_tweets(self, tweets_df: pd.DataFrame, sample_size: int = None) -> List[Dict]:
        """Process tweets and classify users by aggregating their posts"""
        print("Starting tweet classification...")
        
        # Sample tweets if specified
        if sample_size and len(tweets_df) > sample_size:
            tweets_sample = tweets_df.sample(n=sample_size, random_state=42)
            print(f"Sampling {sample_size} tweets from {len(tweets_df)} total")
        else:
            tweets_sample = tweets_df
        
        # Group tweets by user
        user_posts = {}
        for idx, row in tweets_sample.iterrows():
            post_text = str(row['text']).strip()
            user_id = row.get('author_id', 'unknown')
            username = row.get('user_username', 'unknown')
            
            # Skip very short posts or retweets without original content
            if len(post_text) < 10 or post_text.startswith('RT @'):
                continue
            
            user_key = f"{user_id}_{username}"
            if user_key not in user_posts:
                user_posts[user_key] = {
                    'user_id': user_id,
                    'username': username,
                    'posts': []
                }
            user_posts[user_key]['posts'].append(post_text)
        
        print(f"Found {len(user_posts)} users with valid posts")
        
        results = []
        
        # Process each user
        for user_key, user_data in tqdm(user_posts.items(), desc="Classifying users"):
            # Combine user's posts for classification
            combined_posts = " | ".join(user_data['posts'][:5])  # Limit to first 5 posts to avoid token limits
            
            # Classify based on combined posts
            classification = self.classify_post(combined_posts)
            
            result = {
                'User_ID': user_data['user_id'],
                'Username': user_data['username'],
                'User_Posts': combined_posts,
                'Predicted_Labels': ', '.join(classification.get('applied_labels', [])),
                'Manual_Labels': '',  # Will be filled in later
                'Justification': classification.get('justification', '')
            }
            
            results.append(result)
            
            # Rate limiting - wait briefly between API calls
            time.sleep(0.1)
        
        self.processed_results = results
        print(f"Completed classification of {len(results)} users")
        return results
    
    def save_results(self, output_file: str):
        """Save results to CSV file"""
        if not self.processed_results:
            print("No results to save")
            return
            
        df = pd.DataFrame(self.processed_results)
        
        # Use | as separator as specified in instructions
        df.to_csv(output_file, sep='|', index=False)
        print(f"Results saved to {output_file}")
    
    def load_manual_labels(self, manual_coded_file: str) -> Dict:
        """Load manual labels from coded data"""
        print("Loading manually coded data...")
        manual_df = pd.read_excel(manual_coded_file)
        
        # Create mapping from username to manual labels
        manual_labels = {}
        for idx, row in manual_df.iterrows():
            username = str(row['screen_name']).strip()
            labels = []
            
            # Collect labels from all label columns
            for col in ['New_Aggregate_Labels', 'New_Aggregate_Labels.1', 'New_Aggregate_Labels.2', 'New_Aggregate_Labels.3', 'New_Aggregate_Labels.4']:
                if col in row and pd.notna(row[col]):
                    label = str(row[col]).strip()
                    if label and label != 'nan':
                        labels.append(label)
            
            if labels:
                manual_labels[username] = ', '.join(labels)
        
        print(f"Loaded manual labels for {len(manual_labels)} users")
        return manual_labels
    
    def add_manual_labels_to_results(self, manual_labels: Dict):
        """Add manual labels to classification results"""
        for result in self.processed_results:
            username = str(result['Username']).strip()
            result['Manual_Labels'] = manual_labels.get(username, 'Not Available')
    
    def calculate_metrics(self) -> Dict:
        """Calculate accuracy, precision, and recall metrics"""
        if not self.processed_results:
            return {}
        
        # Prepare data for metrics calculation
        true_labels_sets = []
        pred_labels_sets = []
        
        for result in self.processed_results:
            manual_labels = result.get('Manual_Labels', '')
            predicted_labels = result.get('Predicted_Labels', '')
            
            # Skip if no manual labels available
            if manual_labels == 'Not Available' or not manual_labels:
                continue
            
            # Convert comma-separated labels to sets (normalized)
            true_set = set([label.strip().lower() for label in manual_labels.split(',') if label.strip()])
            pred_set = set([label.strip().lower() for label in predicted_labels.split(',') if label.strip()])
            
            true_labels_sets.append(true_set)
            pred_labels_sets.append(pred_set)
        
        if not true_labels_sets:
            return {"error": "No manual labels available for comparison"}
        
        # Calculate metrics
        total_comparisons = len(true_labels_sets)
        exact_matches = sum(1 for true_set, pred_set in zip(true_labels_sets, pred_labels_sets) if true_set == pred_set)
        
        # Calculate precision, recall, F1 for each user
        precisions = []
        recalls = []
        f1_scores = []
        
        for true_set, pred_set in zip(true_labels_sets, pred_labels_sets):
            if len(pred_set) == 0:
                precision = 0
            else:
                precision = len(true_set.intersection(pred_set)) / len(pred_set)
            
            if len(true_set) == 0:
                recall = 0
            else:
                recall = len(true_set.intersection(pred_set)) / len(true_set)
            
            if precision + recall == 0:
                f1 = 0
            else:
                f1 = 2 * (precision * recall) / (precision + recall)
            
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
        
        # Calculate averages
        avg_precision = sum(precisions) / len(precisions) if precisions else 0
        avg_recall = sum(recalls) / len(recalls) if recalls else 0
        avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0
        exact_accuracy = exact_matches / total_comparisons if total_comparisons > 0 else 0
        
        metrics = {
            'total_users_compared': total_comparisons,
            'exact_match_accuracy': exact_accuracy,
            'average_precision': avg_precision,
            'average_recall': avg_recall,
            'average_f1_score': avg_f1,
            'exact_matches': exact_matches
        }
        
        return metrics
    
    def save_results_with_metrics(self, output_file: str, manual_coded_file: str = None):
        """Save results with manual labels and metrics in proper CSV format"""
        if not self.processed_results:
            print("No results to save")
            return
        
        # Load and add manual labels if available
        if manual_coded_file:
            manual_labels = self.load_manual_labels(manual_coded_file)
            self.add_manual_labels_to_results(manual_labels)
        
        # Calculate metrics
        metrics = self.calculate_metrics()
        
        # Clean up the data for proper CSV format
        cleaned_results = []
        for result in self.processed_results:
            cleaned_result = {
                'User_ID': str(result['User_ID']),
                'Username': str(result['Username']),
                'User_Posts': str(result['User_Posts']).replace('\n', ' ').replace('\r', ' '),
                'Predicted_Labels': str(result['Predicted_Labels']),
                'Manual_Labels': str(result['Manual_Labels']),
                'Reasoning': str(result['Justification']).replace('\n', ' ').replace('\r', ' ')
            }
            cleaned_results.append(cleaned_result)
        
        # Create DataFrame with clean structure
        df = pd.DataFrame(cleaned_results)
        
        # Save main results as CSV
        df.to_csv(output_file, index=False)
        print(f"Results saved to {output_file}")
        
        # Save metrics separately in a metrics file
        if metrics and 'error' not in metrics:
            metrics_file = output_file.replace('.csv', '_metrics.txt')
            with open(metrics_file, 'w') as f:
                f.write("CLASSIFICATION METRICS\n")
                f.write("=" * 30 + "\n\n")
                f.write(f"Total Users Compared: {metrics['total_users_compared']}\n")
                f.write(f"Exact Match Accuracy: {metrics['exact_match_accuracy']:.3f}\n")
                f.write(f"Average Precision: {metrics['average_precision']:.3f}\n")
                f.write(f"Average Recall: {metrics['average_recall']:.3f}\n")
                f.write(f"Average F1 Score: {metrics['average_f1_score']:.3f}\n")
                f.write(f"Exact Matches: {metrics['exact_matches']}\n")
            
            print(f"Metrics saved to {metrics_file}")
        
        # Print metrics summary
        if metrics and 'error' not in metrics:
            print("\nClassification Metrics:")
            print(f"Total Users Compared: {metrics['total_users_compared']}")
            print(f"Exact Match Accuracy: {metrics['exact_match_accuracy']:.3f}")
            print(f"Average Precision: {metrics['average_precision']:.3f}")
            print(f"Average Recall: {metrics['average_recall']:.3f}")
            print(f"Average F1 Score: {metrics['average_f1_score']:.3f}")
        else:
            print(f"Metrics calculation issue: {metrics}")
    
    def validate_against_manual_coding(self, manual_coded_file: str):
        """Legacy method - now integrated into save_results_with_metrics"""
        pass
        
def main():
    # Load environment variables from .env file
    load_dotenv()
    
    # Get API key from environment variable
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("Error: Please set your OpenAI API key in the .env file")
        print("Edit the .env file and replace 'your_openai_api_key_here' with your actual API key")
        return
    
    # Get optional configuration from environment
    model = os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo')
    sample_size = int(os.getenv('SAMPLE_SIZE', '50'))
    
    # Initialize classifier
    classifier = IdentityClassifier(api_key, model)
    
    # File paths
    data_dir = "/Users/engs2742/Identity_classifier/data"
    label_mapping_file = os.path.join(data_dir, "New_Label_Mapping0226.xlsx")
    user_file = os.path.join(data_dir, "user_descriptions_with_preds.xlsx")
    tweets_file = os.path.join(data_dir, "tweets_data_original_copy.xlsx")
    manual_coded_file = os.path.join(data_dir, "NEW_Coded_Bios_and_Labels0229.xlsx")
    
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

if __name__ == "__main__":
    main()