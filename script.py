# Ustawienie akceleracji sprzętowej
import torch

print(f"CUDA available: {torch.cuda.is_available()}")

# Wczytanie danych

import pandas as pd
import json
from datasets import load_dataset
import random

# Kolumny w zbiorze

DOCUMENT = "document"
EXTRACT_KW = "extractive_keyphrases"
ABSTRACT_KW = "abstractive_keyphrase"

def load_jsonl(file_path) -> pd.DataFrame:
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return pd.DataFrame(data)

# Przygotowanie par treningowych

from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer.losses import CosineSimilarityLoss, MultipleNegativesRankingLoss
from torch.utils.data import DataLoader

# doc_arr = train_df.iloc[0][DOCUMENT]
# doc = " ".join(doc_arr)

def create_training_pairs_mnrl(dataframe: pd.DataFrame):
    data_dict = {
        "sentence1": [],
        "sentence2": [],
    }
    
    all_keywords = []
    for keywords_list in dataframe[EXTRACT_KW]:
        all_keywords.extend(keywords_list)
        
    for index, row in dataframe.iterrows():
        abstract = " ".join(row[DOCUMENT])
        true_keywords = row[EXTRACT_KW]
            
        for kw in true_keywords:
            # Wrzucamy tylko pary pozytywne, negatywne są losowane automatycznie
            data_dict["sentence1"].append(abstract)
            data_dict["sentence2"].append(kw)
            
    return data_dict

def create_training_pairs_csl(dataframe: pd.DataFrame):
    data_dict = {
        "sentence1": [],
        "sentence2": [],
        "score": []
    }
    
    all_keywords = []
    for keywords_list in dataframe[EXTRACT_KW]:
        all_keywords.extend(keywords_list)
        
    for index, row in dataframe.iterrows():
        abstract = " ".join(row[DOCUMENT])
        true_keywords = row[EXTRACT_KW]
            
        for kw in true_keywords:
            # Para pozytywnwa
            data_dict["sentence1"].append(abstract)
            data_dict["sentence2"].append(kw)
            data_dict["score"].append(1.0)
            
            # Para negatywna
            random_kw = random.choice(all_keywords)
            while random_kw in true_keywords:
                random_kw = random.choice(all_keywords)
                 
            data_dict["sentence1"].append(abstract)
            data_dict["sentence2"].append(random_kw)
            data_dict["score"].append(0.0)
            
    return data_dict

# Trening

def train_sbert(dataset, save_path: str, loss_func, train_args=None):
    model_name = 'all-MiniLM-L6-v2' 
    print(f"Using pre-trained model: {model_name}...")
    model = SentenceTransformer(model_name)

    loss = loss_func(model)

    args = train_args
    # Hiperparametry uczenia
    if train_args is None:
        args = SentenceTransformerTrainingArguments(
            output_dir=save_path,
            num_train_epochs=1,
            per_device_train_batch_size=16,       
            warmup_ratio=0.1,
            save_strategy="epoch",
            save_total_limit=2,
            logging_steps=500
        )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        loss=loss,
    )

    print("Fine tuning the model...")
    trainer.train()
    print("Training finished.")

    return model

def load_tuned_model(path: str):
    return SentenceTransformer(path)

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def extract_keywords(model, abstract, top_num : int = 5):
    vectorizer = CountVectorizer(ngram_range=(1, 6), stop_words="english")
    vectorizer.fit([abstract])
    candidates = vectorizer.get_feature_names_out()

    doc_embedding = model.encode([abstract])
    candidate_embeddings = model.encode(candidates)
    similarities = cosine_similarity(doc_embedding, candidate_embeddings)

    best_indices = np.argsort(similarities[0])[-top_num:][::-1]

    return np.array(candidates)[best_indices]

judge_model = SentenceTransformer('all-mpnet-base-v2')

def calculate_semantic_hits(predicted_kws, true_kws, judge_model, threshold=0.75):
    if not predicted_kws or not true_kws:
        return 0
        
    pred_embeddings = judge_model.encode(predicted_kws, show_progress_bar=False)
    true_embeddings = judge_model.encode(true_kws, show_progress_bar=False)
    
    similarity_matrix = cosine_similarity(pred_embeddings, true_embeddings)
    
    hits = 0
    for i in range(len(predicted_kws)):
        if np.max(similarity_matrix[i]) >= threshold:
            hits += 1
            
    return hits

def evaluate_keyword_extraction(df, model, top_num: int = 5):
    precisions = []
    recalls = []
    
    for index, row in df.iterrows():
        text = str(row[DOCUMENT])
        
        true_kws = row[EXTRACT_KW]
        true_kws = [str(kw).lower().strip() for kw in true_kws]
        
        pred_kws = extract_keywords(model, text, top_num)
        pred_kws = [kw.lower().strip() for kw in pred_kws]
        
        num_hits = calculate_semantic_hits(pred_kws, true_kws, judge_model)
        # num_hits = len(set(pred_kws).intersection(set(true_kws)))
        
        precision = num_hits / len(pred_kws) if len(pred_kws) > 0 else 0.0
        precisions.append(precision)
        
        recall = num_hits / len(true_kws) if len(true_kws) > 0 else 0.0
        recalls.append(recall)
        
    avg_precision = np.mean(precisions)
    avg_recall = np.mean(recalls)
    
    # Wzór na F1 Score (Harmoniczna średnia Precision i Recall)
    if (avg_precision + avg_recall) > 0:
        f1_score = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
    else:
        f1_score = 0.0
        
    print(f"Average Metrics (N={len(df)})")
    print("=========================================")
    print(f"Av Precision: {avg_precision:.4f}")
    print(f"Av Recall:    {avg_recall:.4f}")
    print(f"F1 Score:     {f1_score:.4f}")
    print("=========================================")
    
    return avg_precision, avg_recall, f1_score

# Eksperyment 1

do_experiment_1 = False

if do_experiment_1:
    train_df = load_jsonl('inspec/train.jsonl')
    test_df = load_jsonl('inspec/test.jsonl')
    valid_df = load_jsonl('inspec/valid.jsonl')

    dataset_dict = create_training_pairs_mnrl(train_df)
    train_dataset = Dataset.from_dict(dataset_dict)

    model_0 = load_tuned_model("models/inspec-e1-bs16-mnrl/checkpoint-400")
    model_1 = load_tuned_model("models/inspec-e1-bs16/checkpoint-800")
    model_base = load_tuned_model("all-MiniLM-L6-v2")

    models = [model_0, model_1, model_base]

    for i, model in enumerate(models):
        print(f"Model {i} evalutaion")
        evaluate_keyword_extraction(test_df, model, top_num=10)
# Eksperyment ze zbiorem KP20K

do_ex_2 = False
if do_ex_2:
    train_df = load_jsonl('kp20k/train.jsonl')
    test_df = load_jsonl('kp20k/test.jsonl')
    valid_df = load_jsonl('kp20k/valid.jsonl')

    dataset_dict = create_training_pairs_mnrl(train_df)
    train_dataset = Dataset.from_dict(dataset_dict)

    args_mnrl = SentenceTransformerTrainingArguments(
        output_dir="models/kp20k-mnrl",
        num_train_epochs=1,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        warmup_steps=2000,
        save_strategy="steps",
        save_steps=10000, 
        save_total_limit=2,
        logging_steps=500, 
        fp16=True
    )

    model_mnrl = train_sbert(train_dataset, "models/kp20k-mnrl", MultipleNegativesRankingLoss)
    print(f"KP20L MNRL evalutaion")
    evaluate_keyword_extraction(test_df, model_mnrl, top_num=10)

# Eksperyment ze zbiorem KP20K

do_ex_3 = False
if do_ex_3:
    train_df = load_jsonl('kp20k/train.jsonl')
    test_df = load_jsonl('kp20k/test.jsonl')
    valid_df = load_jsonl('kp20k/valid.jsonl')

    dataset_dict = create_training_pairs_csl(train_df)
    train_dataset = Dataset.from_dict(dataset_dict)

    args_csl = SentenceTransformerTrainingArguments(
        output_dir="models/kp20k-csl",
        
        num_train_epochs=1,                 
        per_device_train_batch_size=32,
        gradient_accumulation_steps=1,
        learning_rate=1e-5,
        warmup_steps=3000,
        save_strategy="steps",
        save_steps=15000,
        save_total_limit=2,
        logging_steps=500,
        fp16=True
    )

    model_csl = train_sbert(train_dataset, "models/kp20k-csl", CosineSimilarityLoss, args_csl)

    print(f"KP20L CSL evalutaion")
    evaluate_keyword_extraction(test_df, model_csl, top_num=10)

# Kompletne wyniki
results = {
    "KP20k_MNRL": {"Precision": 0.0919, "Recall": 0.4458, "F1_Score": 0.1523},
    "KP20k_CSL": {"Precision": 0.0516, "Recall": 0.2179, "F1_Score": 0.0834},
    "Inspec_CSL": {"Precision": 0.1952, "Recall": 0.3958, "F1_Score": 0.2615},
    "Inspec_MNRL": {"Precision": 0.1594, "Recall": 0.3177, "F1_Score": 0.2123},
    "Model_Bazowy": {"Precision": 0.2280, "Recall": 0.4501, "F1_Score": 0.3027}
}