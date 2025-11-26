import torch
import torch.nn as nn
import pickle

class SGNSModel(torch.nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        """Initialize the SGNS model with input and output embeddings."""
        super(SGNSModel, self).__init__()
        self.input_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.output_embeddings = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, target_words, context_words, negative_words):
        pass  

def load_model(filepath, vocab_size = None, embedding_dim = None, device='cpu'):
    model = SGNSModel(vocab_size, embedding_dim)
    # gpu
    # model.load_state_dict(torch.load(filepath))
    # cpu
    model.load_state_dict(torch.load(filepath, map_location = torch.device('cpu')))

    model = model.to(device)
    model.eval()
    return model

def load_vocab(vocab_filepath):
    with open(vocab_filepath, 'rb') as f:
        vocab_data = pickle.load(f)
    return vocab_data['vocab_to_idx'], vocab_data['idx_to_vocab']