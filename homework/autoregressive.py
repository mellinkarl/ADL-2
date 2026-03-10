import abc

import torch


def load() -> torch.nn.Module:
    from pathlib import Path

    model_name = "AutoregressiveModel"
    model_path = Path(__file__).parent / f"{model_name}.pth"
    print(f"Loading {model_name} from {model_path}")
    return torch.load(model_path, weights_only=False)


class Autoregressive(abc.ABC):
    """
    Base class for all autoregressive models.
    Implement a specific model below.
    """

    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Take a tensor x (B, h, w) if integers as input.
        Produce a probability over the next token as an output (B, h, w, n_token).
        Make sure the model is auto-regressive:
          - The first output result[:, 0, 0] does not depend on any input
          - The second output result[:, 0, 1] depends only on x[:, 0, 0]
          - etc.

        Hint 1: Flatten the tensor into a sequence.
        Hint 2: A positional embedding can help, but is not required.
        Hint 3: You need to shift the input sequence by 1 position. Do this after embedding the
                values, and before passing them through your model. (torch.concat or
                torch.nn.ConstantPad1d both work)
        """

    def generate(self, B: int = 1, h: int = 20, w: int = 30, device=None) -> torch.Tensor:  # noqa
        """
        Use your generative model to produce B new token images of size (B, h, w) and type (int/long).
        """


class AutoregressiveModel(torch.nn.Module, Autoregressive):
    """
    Implement an auto-regressive model.
    The input is a set of patch tokens (integers), the output is an image of probability.
    You need to implicitly shift your inputs by one position in the forward pass.
    Make sure n_tokens matches your BSQ dimension (2**codebook_bits_).

    Hint: You will need the torch.nn.Embedding function
    Hint: You can use torch.nn.TransformerEncoderLayer if you'd like
    Hint: You can complete this homework without using positional embeddings
    """

    def __init__(self, d_latent: int = 128, n_tokens: int = 2**10):
        super().__init__()
        self.embed = torch.nn.Embedding(n_tokens, d_latent)
        self.trans_encoder_layer = torch.nn.TransformerEncoderLayer(
            d_latent, 4, 512, batch_first=True)
        self.out = torch.nn.Linear(d_latent, 1024)


    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B = x.shape[0]
        h = x.shape[1]
        w = x.shape[2]
        x = torch.flatten(x, 1, -1)
        x = self.embed(x)
        shift = torch.zeros(B, 1, x.shape[-1]).to(x.device)
        x = torch.concat((shift, x), dim=1)
        x = x[:, :-1, :]

        mask = torch.nn.Transformer.generate_square_subsequent_mask(x.shape[1]).to(x.device)
        x = self.trans_encoder_layer(x, src_mask=mask)

        x = self.out(x)
        return (x.view(B, h, w, -1), {})
        

    def generate(self, B: int = 1, h: int = 30, w: int = 20, device=None) -> torch.Tensor:  # noqa
        x = torch.zeros(B, h, w, dtype=torch.long).to(device)
        for i in range(h):
            for j in range(w):
                out, dictionary = self.forward(x)
                logits = out[:, i, j, :]
                probabilities = torch.softmax(logits, dim=-1)

                # Multinomial samples & returns indices:
                # https://www.codecademy.com/resources/docs/pytorch/tensor-operations/multinomial
                sample = torch.multinomial(probabilities, 1)

                x[:, i, j] = torch.flatten(sample)

        return x

