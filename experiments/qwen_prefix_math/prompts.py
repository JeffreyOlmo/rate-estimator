"""Fixed-length visible prefixes with complete mathematical reference lines.

Only the question and four options enter the query. The number of leading
reference lines depends on their token budget. Never crop a target question,
choose examples by label or topic, or pad with special tokens.
"""

import json
from pathlib import Path

from .data import safe

CUE = [198, 248069, 271, 15666, 25]
CHOICES = [357, 417, 351, 414]
START = "<|im_start|>"
END = "<|im_end|>\n"
ASSISTANT = START + "assistant\n<think>\n"
SYSTEM = (
    START
    + "system\nYou solve competition mathematics problems. Use a concise scratchpad "
    "to work out the result and check the options. After thinking, give only "
    "the word Answer followed by a colon and the correct letter A, B, C or D.\n"
    "Mathematical reference\n"
)

# Independent, fixed examples. Qwen's thinking chat template renders previous
# assistant turns as ordinary text when a later user question is present.
EXAMPLES = (
    (
        "What is the remainder when 7^35 is divided by 11?",
        ("5", "7", "10", "9"),
        "Modulo 11, 7^2 is 5, 7^4 is 3 and 7^5 is 10. Thus 7^35 is (-1)^7, giving 10.",
        "C",
    ),
    (
        "If x+y=5 and xy=-3, what is x^3+y^3?",
        ("170", "140", "110", "120"),
        "Use (x+y)^3 - 3xy(x+y) = 125 + 45 = 170.",
        "A",
    ),
    (
        "How many four-digit even numbers have distinct digits all taken from 1 through 6?",
        ("120", "240", "360", "180"),
        "There are 3 choices for the units digit and then 5, 4 and 3 choices for the others. Their product is 180.",
        "D",
    ),
    (
        "The legs of a right triangle have lengths 20 and 21. Find its inradius.",
        ("4", "6", "7", "8"),
        "The hypotenuse is 29. The inradius is (20+21-29)/2 = 6.",
        "B",
    ),
)

REFERENCE = """A positive integer factors uniquely into prime powers.
The divisor count of a positive integer is the product of its prime exponents increased by one each.
For positive integers a and b, gcd(a,b) times lcm(a,b) equals ab.
If p is prime and p does not divide a, then a^(p-1) is congruent to 1 modulo p.
Congruences with pairwise coprime moduli have one simultaneous solution modulo their product.
The exponent of a prime p in n! is the sum of floor(n/p^k) over positive k.
Squares modulo 4 give only 0 or 1.
The sum of integers from 1 to n is n(n+1)/2.
The sum of their squares is n(n+1)(2n+1)/6.
The sum of their cubes is the square of n(n+1)/2.
The first n terms of a geometric series starting at a sum to a(1-r^n)/(1-r) for ratio r different from 1.
For an arithmetic sequence, multiply its number of terms by the average of the two endpoints to get the sum.
Choosing k elements from n without order gives n!/(k!(n-k)!) possibilities.
The number of ways to permute n objects with identical groups is n! divided by the product of group factorials.
The number of nonnegative integer solutions to x+y+z=n is (n+1)(n+2)/2 for nonnegative integer n.
Inclusion and exclusion for two sets counts each element in the intersection only once.
For independent events, multiply the individual probabilities to find their joint probability.
The probability of at least one success equals one minus the probability of no successes.
Expected values add even if the random variables are dependent.
For ax^2+bx+c=0 with a nonzero, the roots sum to -b/a and multiply to c/a.
The remainder upon dividing a polynomial P(x) by x-a is P(a).
The coefficient of x^k in (1+x)^n is the binomial coefficient n choose k.
The difference of two squares factors as (a-b)(a+b).
The identity (a+b)^2 = a^2 + 2ab + b^2 is useful for completing a square.
For positive numbers, the arithmetic mean is at least the geometric mean.
An absolute value is always nonnegative.
Before multiplying inequalities by an expression, check its sign.
Squaring both sides can introduce extraneous roots.
The base of a real logarithm must be positive and different from 1.
The argument of a real logarithm must be positive.
The area of a triangle equals half the product of a base and its corresponding altitude.
For any triangle the area equals its inradius times its semiperimeter.
Heron's formula gives squared triangle area s(s-a)(s-b)(s-c), with s the semiperimeter.
The law of cosines gives c^2 = a^2 + b^2 - 2ab cos(C).
A regular polygon of n sides has interior angles summing to (n-2) times 180 degrees.
An inscribed angle subtending a diameter is a right angle.
The area of a circle of radius r is pi times r squared.
The circumference of a circle of radius r is 2 pi r.
The volume of a sphere is four thirds of pi times its radius cubed.
The surface area of a sphere is four times pi times its radius squared.
The volume of a cone is one third of its base area times its perpendicular height.
Similar triangles have proportional corresponding sides.
The ratio of areas of similar figures is the square of their linear scale factor.
The slopes of two perpendicular nonvertical lines multiply to negative one.
The midpoint of a segment is the coordinatewise average of its endpoints.
The square of the distance between two points is the sum of the squared coordinate differences.
The sine and cosine of an angle have squares summing to one.
The modulus of a product of complex numbers equals the product of their moduli.
The imaginary unit satisfies i^2 = -1.
Complex conjugate pairs have real sums and products.
The product of a complex number and its conjugate is its squared modulus.
For real x, the floor of x is the greatest integer at most x.
Check whether endpoints are included when counting integers in an interval.
The parity of a sum depends on the number of odd terms.
For positive integers, divisibility by 9 depends only on the digit sum.
For divisibility by 4 in base ten, only the last two digits matter.
The count of multiples of k from 1 through n is floor(n/k) for positive integers k and n.
The length of the diagonal of a square is its side length times the square root of two.
The ratio of consecutive nonzero terms in a geometric progression is constant.
The empty product equals one.
Zero factorial equals one.
Angles in a triangle add to 180 degrees.
All radii of a circle have equal length.
One revolution equals 360 degrees.
One hour contains 60 minutes.
One day contains 24 hours.
A week lasts seven days.
There are twelve months in a year.
All probabilities lie between zero and one."""


def user(question, choices):
    if len(choices) != 4 or len(set(choices)) != 4:
        raise ValueError("Expected four different options")
    text = (
        question.strip()
        + "\n"
        + "\n".join(f"{k}. {v}" for k, v in zip("ABCD", choices))
    )
    if "<|" in text or "<think>" in text or "</think>" in text:
        raise ValueError("Special token text in user data")
    return START + "user\n" + text + END


def demonstrations():
    return "".join(
        user(q, options) + START + "assistant\n" + work + "\nAnswer: " + letter + END
        for q, options, work, letter in EXAMPLES
    )


class Format:
    def __init__(self, tokenizer, length):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.length = length
        if self.ids("\n</think>\n\nAnswer:") != CUE or [
            self.ids(" " + s) for s in "ABCD"
        ] != [[v] for v in CHOICES]:
            raise ValueError("Unexpected Qwen chat tokenizer")
        self.head = self.ids(SYSTEM)
        self.examples = self.ids(END + demonstrations())
        self.tail = self.ids(ASSISTANT)
        # Subset sums of complete reference lines. Prefer the earliest lines
        # and use exactly the amount of space left after the fixed material.
        self.notes = {0: []}
        for line in REFERENCE.splitlines():
            tokens = self.ids(line + "\n")
            for budget in list(self.notes):
                size = budget + len(tokens)
                if size <= length and size not in self.notes:
                    self.notes[size] = self.notes[budget] + tokens

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode(self, question, choices):
        query = self.ids(user(question, choices))
        budget = (
            self.length
            - len(self.head)
            - len(self.examples)
            - len(query)
            - len(self.tail)
        )
        if budget not in self.notes:
            raise ValueError(
                f"Cannot fit complete prompt using {budget} reference tokens"
            )
        ids = self.head + self.notes[budget] + self.examples + query + self.tail
        if len(ids) != self.length or not safe(ids + CUE):
            raise ValueError("Invalid prefix")
        return ids


def build(path, tokenizer, length=1024):
    import torch

    formatter = Format(tokenizer, length)
    rows = {split: [] for split in ("offline", "valid", "train", "test")}
    seen = set()
    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in seen or row["label"] not in range(4):
                raise ValueError("Duplicate ID or invalid option")
            seen.add(row["id"])
            seq = formatter.encode(row["question"], row["choices"])
            rows[row["split"]].append((seq, row))
    return {
        split: dict(
            x=torch.tensor([seq for seq, r in pairs], dtype=torch.long).reshape(
                len(pairs), length
            ),
            y=torch.tensor([r["label"] for seq, r in pairs], dtype=torch.long),
            id=[r["id"] for seq, r in pairs],
            level=torch.tensor([r["level"] for seq, r in pairs], dtype=torch.long),
            topic=[r["topic"] for seq, r in pairs],
            choices=[r["choices"] for seq, r in pairs],
        )
        for split, pairs in rows.items()
    }
