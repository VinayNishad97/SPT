import re;
import tiktoken;
import torch;
from torch.utils.data import Dataset, DataLoader
def main() -> None:
    print(".")
with open("./data/the-verdict.txt","r",encoding="utf-8") as f:
    raw_text = f.read();

class gptDataSet(Dataset):
    def __init__(self,txt,tokenizer,max_length,stride):
        self.input_ids  = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt,allowed_special={"<|endoftext|>"})
        # use the sliding window to chunk the book into overlapping sequence of max_length
        #  input and target
        for i in range(0,len(token_ids)-max_length,stride):
            input_chunk = token_ids[i:i+max_length]
            target_chunk = token_ids[i+1:i+max_length+1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))
    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self,idx):
        return self.input_ids[idx],self.target_ids[idx]

def create_dataloaderV1(txt,batch_size=4,max_length=256,stride=128,shuffle=True,drop_last=True,
                        num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")

    dataset = gptDataSet(txt,tokenizer,max_length,stride)

    dataloader= DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )
    return dataloader


max_length = 4
dataloader = create_dataloaderV1(raw_text,batch_size=8,max_length=max_length,stride=max_length,shuffle=False)
data_iter = iter(dataloader)
inputs,targets = next(data_iter)

print(inputs);
input_ids = torch.tensor([2,3,5,1])

vocab_size = 50257
output_dim = 256
torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(vocab_size,output_dim)
token_embedding = embedding_layer(inputs)
context_length = max_length;
pos_ebedding_layer = torch.nn.Embedding(context_length,output_dim)
pos_ebeddings = pos_ebedding_layer(torch.arange(max_length))
print(pos_ebeddings.shape)
print(token_embedding.shape)
