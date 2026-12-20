"""Tokenizer that tokenize words into numerical ids that model can learn on"""

import json

class Tokenizer:
    
    def __init__(self):
        self.word_to_token = {
            "<PAD>": 0, # padding
            "<SOS>": 1, # start of sequence
            "<EOS>": 2, # end of sequence
            "<UNK>": 3, # unknown token thats not in vocubulary
        }
        
        self.token_to_word = {
            token : word for word, token in self.word_to_token.items()
        }
        
        self.load_vocab()
        
    def load_vocab(self, path="data/vocab.json"):
        with open(path, "r") as f:
            self.word_to_token = json.load(f)

        self.token_to_word = {
            idx: word
            for word, idx in self.word_to_token.items()
        }
        
    
    def build_vocab(self, word_counts, vocab_size=5000):
        for word, frequency in word_counts.most_common(vocab_size):

            if word not in self.word_to_token:
                token = len(self.word_to_token)

                self.word_to_token[word] = token
                self.token_to_word[token] = word
        
    
    def encode(self, sentence):
        words = sentence.lower().split()
        tokens = [self.word_to_token["<SOS>"]
                  ]
        for word in words:
            tokens.append(
                self.word_to_token.get(word, self.word_to_token["<UNK>"])
            )
        
        tokens.append(self.word_to_token["<EOS>"])
        return tokens
    
    
    def decode(self, tokens):
        words = []
        
        for token in tokens:
            word = self.token_to_word.get(token)
            
            if word == "<EOS>":
                break
            
            if word in ("<PAD>", "<SOS>"):
                continue
            
            words.append(word)
        return words
            
        
            
        