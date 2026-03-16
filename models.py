import torch
import torch.nn as nn


class Glove(nn.Module):
    """A simple embedding model based on GloVe.
       https://nlp.stanford.edu/projects/glove/
    """
    def __init__(self, num_embeddings, features):
        super().__init__()
        self.token_embedding = nn.Embedding(num_embeddings, features)
        self.bias = nn.Embedding(num_embeddings, 1)
        nn.init.zeros_(self.bias.weight)

    def forward(self, inputs):
        """Calculates the approximate log count between tokens 1 and 2.

        Args:
          inputs: (2, batch_size) tensor of token index pairs.

        Returns:
          Approximate log count between token1 and token2.
        """
        token1, token2 = inputs[0], inputs[1]
        embed1 = self.token_embedding(token1)   # (batch_size, features)
        embed2 = self.token_embedding(token2)   # (batch_size, features)
        bias1 = self.bias(token1).squeeze(-1)   # (batch_size,)
        bias2 = self.bias(token2).squeeze(-1)   # (batch_size,)
        dot = (embed1 * embed2).sum(dim=-1)     # (batch_size,)
        return dot + bias1 + bias2

    def score_all(self, token):
        """Finds the score of a token vs all tokens.

        Args:
          token: Integer index of the token to find neighbors of.

        Returns:
          Scores of all tokens against the query token.
        """
        embed1 = self.token_embedding(token)            # (features,)
        all_embeds = self.token_embedding.weight        # (num_embeddings, features)
        scores = all_embeds @ embed1                    # (num_embeddings,)
        return scores
