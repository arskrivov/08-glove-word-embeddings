import argparse
import logging
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
import wandb

from cooccurrence_matrix import CooccurrenceGenerator
from models import Glove
from token_dictionary import TokenDictionary


logging.basicConfig(level=logging.INFO)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_input_pattern", required=True,
                        help="Input cooccur.pb.b64.bz2 file pattern.")
    parser.add_argument("--token_dictionary",
                        default="data/dictionaries/token.tstat.pb.b64.bz2",
                        help="The token dictionary file.")
    parser.add_argument("--max_terms", type=int, default=20,
                        help="Max terms per row to dump")
    parser.add_argument("--embedding_dim", type=int, default=64,
                        help="Embedding dimension.")
    parser.add_argument("--batch_size", type=int, default=2048,
                        help="Batch size")
    parser.add_argument("--seed", type=int, default=1701,
                        help="Random number seed.")
    parser.add_argument("--shuffle_buffer_size", type=int, default=5000000,
                        help="Shuffle buffer size")
    parser.add_argument("--terms",
                        default="news,apple,computer,physics,neural,democracy,singapore,livermore",
                        help="CSV of terms to dump")
    parser.add_argument("--checkpoint_dir", default="data/wikipedia_training",
                        help="Location to save checkpoints.")
    parser.add_argument("--checkpoint_every_epochs", type=int, default=20,
                        help="Number of epochs to checkpoint.")
    parser.add_argument("--resume_checkpoint", default=None,
                        help="If not None, resume from this checkpoint.")
    parser.add_argument("--steps_per_epoch", type=int, default=10000,
                        help="Number of training steps per epoch")
    parser.add_argument("--num_epochs", type=int, default=20,
                        help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=0.001,
                        help="Learning rate")
    return parser.parse_args()


def glove_loss(predicted, target):
    """The GloVe weighted loss."""
    weight = torch.clamp(target / 100.0, max=1.0)
    weight = weight ** 0.75
    log_target = torch.log10(1.0 + target)
    loss = (weight * (log_target - predicted) ** 2).mean()
    return loss


def find_knn(model, token):
    """Finds k-nearest neighbors for a single token."""
    with torch.no_grad():
        scores = model.score_all(token)         # (num_embeddings,)
        indices = torch.argsort(scores, dim=0)  # sorted ascending
    return scores, indices


def dump_knn(model, tokens, token_dictionary):
    """Dumps the k-nearest neighbors of tokens."""
    for token in tokens:
        query_word = token_dictionary.get_token_from_embedding_index(token.item())
        scores, indices = find_knn(model, token)
        knn = []
        for j in range(10):
            idx = indices[-(j + 1)].item()
            word = token_dictionary.get_token_from_embedding_index(idx)
            score = scores[idx].item()
            knn.append("%s:%f" % (word, score))
        logging.info("Nearest neighbors for %s: %s", query_word, " ".join(knn))


def save_checkpoint(model, optimizer, step, checkpoint_dir):
    """Saves the model and optimizer state."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    filename = os.path.join(checkpoint_dir, "checkpoint-%05d.pt" % step)
    torch.save({
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, filename)
    logging.info("Saved checkpoint to %s", filename)


def train_epoch(model, optimizer, steps_per_epoch, train_it, device):
    """Trains for one epoch."""
    model.train()
    epoch_loss = []
    for _ in range(steps_per_epoch):
        inputs, targets = next(train_it)
        # inputs shape: (batch_size, 2), targets shape: (batch_size,)
        inputs = inputs.to(device, dtype=torch.long)
        targets = targets.to(device)
        optimizer.zero_grad()
        predicted = model(inputs.T)  # transpose to (2, batch_size)
        loss = glove_loss(predicted, targets)
        loss.backward()
        optimizer.step()
        epoch_loss.append(loss.item())
    return np.mean(epoch_loss)


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logging.info("Using device: %s", device)

    wandb.init(project="recsys-wikipedia-glove", config={**vars(args), "device": str(device)})

    token_dictionary = TokenDictionary(args.token_dictionary)
    num_tokens = token_dictionary.get_embedding_dictionary_size()

    debug_tokens = []
    for word in args.terms.split(','):
        token = token_dictionary.get_embedding_index(word)
        debug_tokens.append(token)
    debug_tokens = torch.tensor(debug_tokens, dtype=torch.long).to(device)

    model = Glove(num_embeddings=num_tokens, features=args.embedding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    if args.resume_checkpoint:
        logging.info("Resuming from %s", args.resume_checkpoint)
        checkpoint = torch.load(args.resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    train_data = CooccurrenceGenerator(args.train_input_pattern)
    dataset = train_data.get_dataset(shuffle_size=args.shuffle_buffer_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=2, persistent_workers=True)
    train_it = iter(dataloader)

    for step in range(args.num_epochs):
        logging.info("Epoch %d", step)
        if step % args.checkpoint_every_epochs == 0:
            save_checkpoint(model, optimizer, step, args.checkpoint_dir)
        dump_knn(model, debug_tokens, token_dictionary)
        train_loss = train_epoch(model, optimizer, args.steps_per_epoch, train_it, device)
        logging.info("Training loss %f", train_loss)
        wandb.log({"train_loss": train_loss})

    art = wandb.Artifact(f"glove-wikipedia-{wandb.run.id}", type="model")
    with art.new_file("glove.pt", "wb") as f:
        torch.save(model.state_dict(), f)
    wandb.log_artifact(art)


if __name__ == "__main__":
    main()
