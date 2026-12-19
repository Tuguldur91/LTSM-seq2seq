"""Tokenizer that tokenize words into numerical ids that model can learn on"""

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
    
    def build_vocab(self, sentence):
        
        words = sentence.lower().split()
        for word in words:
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
                self.word_to_token.get(word, self.word_to_token.get["<UNK>"])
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
            
        
            
        