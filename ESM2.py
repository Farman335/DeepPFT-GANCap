import torch
import pandas as pd
from transformers import AutoModel, AutoTokenizer

def extract_prottrans_features(protein_sequences, output_csv_path, model_name="Rostlab/prot_bert_bfd"):
    # Load ProtTrans model and tokenizer
    model = AutoModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Tokenize protein sequences
    tokenized_sequences = tokenizer(protein_sequences, padding=True, truncation=True, return_tensors="pt", max_length=1024)

    # Forward pass through ProtTrans model to obtain features
    with torch.no_grad():
        outputs = model(**tokenized_sequences)

    # Extract embeddings from ProtTrans model outputs
    embeddings = outputs.last_hidden_state

    # Take the mean of token embeddings along the sequence dimension
    mean_embeddings = torch.mean(embeddings, dim=1)

    # Convert the tensor to a DataFrame
    df = pd.DataFrame(mean_embeddings.numpy())

    # Save DataFrame to CSV
    df.to_csv(output_csv_path, index=False)

if __name__ == "__main__":
    # Read protein sequences from a file
    input_file_path = 'VEGF_Train_886_914.txt'
    with open(input_file_path, 'r') as file:
        protein_sequences = [line.strip() for line in file]

    # Output CSV file path
    output_csv_path = 'prottrans_features.csv'

    # Extract ProtTrans features and save to CSV
    extract_prottrans_features(protein_sequences, output_csv_path)

    print(f"ProtTrans features saved to {output_csv_path}")
