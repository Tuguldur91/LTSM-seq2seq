import torch
import argparse
from model import LSTMLanguageModel
from tokenizer import Tokenizer

parser = argparse.ArgumentParser(description="LSTM Language Model")

parser.add_argument("--prompt", type=str, default=None)
parser.add_argument("--max-tokens", type=int, default=50)

args = parser.parse_args()

tokenizer = Tokenizer()

# print("Word to token:")
# print(list(tokenizer.word_to_token.items())[:10])

# print("Token to word:")
# print(list(tokenizer.token_to_word.items())[:10])

# print("Encoded:", tokenizer.encode("once upon a time"))
# print("Decoded:", tokenizer.decode([1, 2, 3, 4, 5]))

if args.prompt == "test":
    print("Vocabulary size:", len(tokenizer.word_to_token))
    print("Reverse vocabulary size:", len(tokenizer.token_to_word))
    exit()

# Initialize model
device = torch.device("cpu")
model = LSTMLanguageModel().to(device)

model.load_state_dict(
    torch.load("models/model.pth", map_location=device, weights_only=True)
)
model.eval()

print("Model loaded successfully!")

# Autoregressive generation
@torch.inference_mode()
def generate(prompt, max_tokens=50):
    tokens = tokenizer.encode(prompt)[:-1]

    for _ in range(max_tokens):
        x = torch.tensor([tokens], dtype=torch.long, device=device)

        logits = model(x)

        next_token_logits = logits[:, -1, :]
        
        temperature = 0.8

        probabilities = torch.softmax(
            next_token_logits / temperature,
            dim=-1
        )

        next_token = torch.multinomial(probabilities, 1).item()

        if next_token == tokenizer.word_to_token["<EOS>"]:
            break

        tokens.append(next_token)
        word = tokenizer.token_to_word[next_token]

        print(word, end=" ", flush=True)

    print()

if args.prompt is not None:
    generate(args.prompt, args.max_tokens)

else:
    while True:
        prompt = input("\nprompt: ")

        if prompt.lower() == "exit":
            break

        generate(prompt, args.max_tokens)
