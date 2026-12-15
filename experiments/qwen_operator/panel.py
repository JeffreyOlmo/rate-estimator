PAIR = (21826, 1636)


def valid(tokens):
    return len(tokens) > 0 and all((a, b) != PAIR for a, b in zip(tokens, tokens[1:]))
