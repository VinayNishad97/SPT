import tiktoken;
import torch;
import torch.nn as nn;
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

# print(inputs);
input_ids = torch.tensor([2,3,5,1])

vocab_size = 50257
output_dim = 256
torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(vocab_size,output_dim)
token_embedding = embedding_layer(inputs)
context_length = max_length;
pos_ebedding_layer = torch.nn.Embedding(context_length,output_dim)
pos_ebeddings = pos_ebedding_layer(torch.arange(max_length))
# print(pos_ebeddings.shape)
# print(token_embedding.shape)

inputs = torch.tensor(
    [
        [0.43,0.15,0.89], #your
        [0.55,0.87,0.66], #journey
        [0.57,0.85,0.64], #starts
        [0.22,0.58,0.33], #with
        [0.77,0.25,0.10], #one
        [0.05,0.80,0.55] #step
    ]
)

# class CausalAttention(nn.Module):

#     def __init__(self, d_in, d_out, context_length,
#                  dropout, qkv_bias=False):
#         super().__init__()
#         self.d_out = d_out
#         self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
#         self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
#         self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
#         self.dropout = nn.Dropout(dropout) # New
#         self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1)) # New

#     def forward(self, x):
#         b, num_tokens, d_in = x.shape # New batch dimension b
#         keys = self.W_key(x)
#         queries = self.W_query(x)
#         values = self.W_value(x)

#         attn_scores = queries @ keys.transpose(1, 2) # Changed transpose
#         attn_scores.masked_fill_(  # New, _ ops are in-place
#             self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)  # `:num_tokens` to account for cases where the number of tokens in the batch is smaller than the supported context_size
#         attn_weights = torch.softmax(
#             attn_scores / keys.shape[-1]**0.5, dim=-1
#         )
#         attn_weights = self.dropout(attn_weights) # New

#         context_vec = attn_weights @ values
#         return context_vec

# class MultiHeadAttentionWrapper(nn.Module):

#     def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
#         super().__init__()
#         self.heads = nn.ModuleList(
#             [CausalAttention(d_in, d_out, context_length, dropout, qkv_bias) 
#              for _ in range(num_heads)]
#         )

#     def forward(self, x):
#         return torch.cat([head(x) for head in self.heads], dim=-1)
batch = torch.stack((inputs,inputs),dim=0)
# torch.manual_seed(123)
# context_length = batch.shape[1] # This is the number of tokens
# d_in, d_out = 3, 2
# mha = MultiHeadAttentionWrapper(d_in, d_out, context_length, 0.0, num_heads=2)
# context_vecs = mha(batch)
# print(context_vecs)
# print("context_vecs.shape:", context_vecs.shape)
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads # Reduce the projection dim to match desired output dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length),
                       diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x) # Shape: (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim) 
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head

        # Original mask truncated to the number of tokens and converted to boolean
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)
        
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2) 
        
        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec) # optional projection

        return context_vec

a = torch.tensor([[[[0.2745, 0.6584, 0.2775, 0.8573], #A
[0.8993, 0.0390, 0.9268, 0.7388],
[0.7179, 0.7058, 0.9156, 0.4340]],
[[0.0772, 0.3565, 0.1479, 0.5331],
[0.4066, 0.2318, 0.4545, 0.9737],
[0.4606, 0.5159, 0.4220, 0.5786]]]])

print(a @ a.transpose(2, 3))

first_head = a[0, 0, :, :]
first_res = first_head @ first_head.T
print("First head:\n", first_res)
second_head = a[0, 1, :, :]
second_res = second_head @ second_head.T
print("\nSecond head:\n", second_res)

torch.manual_seed(123)
batch_size, context_length, d_in = batch.shape
d_out = 2
mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads=2)
context_vecs = mha(batch)
print(context_vecs)
print("context_vecs.shape:", context_vecs.shape)