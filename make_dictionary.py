import base64
import nlp_pb2 as nlp_pb
import argparse
import google.protobuf.message
from pyspark import SparkContext
from token_dictionary import TokenDictionary

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, default="output_file/part-00000.bz2", help="The input file.")
    parser.add_argument("--token_output", type=str, default="token_dictionary.txt", help="The output file for the token dictionary.")
    parser.add_argument("--title_output", type=str, default="title_dictionary.txt", help="The output file for the title dictionary.")
    parser.add_argument("--min_token_frequency", type=int, default=5, help="The minimum frequency for a token to be included in the dictionary.")
    parser.add_argument("--max_token_dictionary_size", type=int, default=100000, help="The maximum size of the token dictionary.")
    parser.add_argument("--min_title_frequency", type=int, default=5, help="The minimum frequency for a title to be included in the dictionary.")
    parser.add_argument("--max_title_dictionary_size", type=int, default=100000, help="The maximum size of the title dictionary.")
    return parser.parse_args()


def update_dict_term(term, dictionary):
    """Updates a dictionary with a term."""
    if term in dictionary:
        x = dictionary[term]
    else:
        x = nlp_pb.TokenStat()
        x.token = term
        dictionary[term] = x
    x.frequency += 1


def update_dict_doc(term, dictionary):
    """Updates a dictionary with the doc frequency."""
    dictionary[term].doc_frequency += 1


def count_titles(doc, title_dict):
    """Counts the titles."""
    # Handle the titles.
    all_titles = [doc.primary]
    all_titles.extend(doc.secondary)
    for title in all_titles:
        update_dict_term(title, title_dict)
    title_set = set(all_titles)
    for title in title_set:
        update_dict_doc(title, title_dict)


def count_tokens(doc, token_dict):
    """Counts the tokens."""
    # Handle the tokens.
    for term in doc.tokens:
        update_dict_term(term, token_dict)
    term_set = set(doc.tokens)
    for term in term_set:
        update_dict_doc(term, token_dict)


def parse_document(rdd):
    """Parses documents."""
    def parser(x):
        result = nlp_pb.TextDocument()
        try:
            result.ParseFromString(x)
        except google.protobuf.message.DecodeError:
            result = None
        return result
    output = rdd.map(base64.b64decode)\
        .map(parser)\
        .filter(lambda x: x is not None)
    return output


def process_partition_for_tokens(doc_iterator):
    """Processes a document partition for tokens."""
    token_dict = {}
    for doc in doc_iterator:
        count_tokens(doc, token_dict)
    for token_stat in token_dict.values():
        yield (token_stat.token, token_stat)


def tokenstat_reducer(x, y):
    """Combines two token stats together."""
    x.frequency += y.frequency
    x.doc_frequency += y.doc_frequency
    return x


def make_token_dictionary(text_doc, token_output, min_term_frequency, max_token_dictionary_size):
    """Makes the token dictionary."""
    tokens = text_doc.mapPartitions(process_partition_for_tokens).reduceByKey(tokenstat_reducer).values()
    filtered_tokens = tokens.filter(lambda x: x.frequency >= min_term_frequency)
    all_tokens = filtered_tokens.collect()
    sorted_token_dict = sorted(all_tokens, key=lambda x: x.frequency, reverse=True)
    count = min(max_token_dictionary_size, len(sorted_token_dict))
    for i in range(count):
        sorted_token_dict[i].index = i
    TokenDictionary.save(sorted_token_dict[:count], token_output)


def process_partition_for_titles(doc_iterator):
    """Processes a document partition for titles."""
    title_dict = {}
    for doc in doc_iterator:
        count_titles(doc, title_dict)
    for token_stat in title_dict.values():
        yield (token_stat.token, token_stat)


def make_title_dictionary(text_doc, title_output, min_title_frequency, max_title_dictionary_size):
    """Makes the title dictionary."""
    titles = text_doc.mapPartitions(process_partition_for_titles).reduceByKey(tokenstat_reducer).values()
    filtered_titles = titles.filter(lambda x: x.frequency >= min_title_frequency)
    all_titles = filtered_titles.collect()
    sorted_title_dict = sorted(all_titles, key=lambda x: x.frequency, reverse=True)
    count = min(max_title_dictionary_size, len(sorted_title_dict))
    for i in range(count):
        sorted_title_dict[i].index = i
    TokenDictionary.save(sorted_title_dict[:count], title_output)


def main(args):
    """Main function."""
    sc = SparkContext()
    input_rdd = sc.textFile(args.input_file)
    text_doc = parse_document(input_rdd)
    make_token_dictionary(text_doc, args.token_output, args.min_token_frequency, args.max_token_dictionary_size)
    make_title_dictionary(text_doc, args.title_output, args.min_title_frequency, args.max_title_dictionary_size)


if __name__ == "__main__":
    main(parse_args())
